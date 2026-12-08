import enum
import re
from time import perf_counter
from typing import Any, get_args

import dspy
from dotenv import load_dotenv
from dspy.utils.exceptions import AdapterParseError

from libraries.security.gateway import gateway_token, run_headers


def _enum_types(annotation):
    return [t for t in (annotation, *get_args(annotation)) if isinstance(t, enum.EnumMeta)]


class ChatAdapter(dspy.ChatAdapter):
    """Stock ChatAdapter without the hidden JSONAdapter retry, tolerant of enum spellings.

    Kept under the name ChatAdapter because dspy's StreamListener dispatches on the adapter class name.
    dspy asks the model for "a valid Python TargetAgent" and Llama-3.3 obliges with
    ``TargetAgent.BillingAgent`` or ``TargetAgent('BillingAgent')``; dspy only accepts the bare member.
    gemma-3-4b repeats the prompt's ``# note: the value you produce must ...`` or its own ``# comment`` after
    a value, and writes ``NoneType`` or the field's JSON schema where it means None. It also answers with the
    output fields as one JSON object now and then, keys sometimes still in ``[[ ## field ## ]]``; that is read
    as JSON, without asking the model again.
    gpt-5.4-mini now and then writes the marker of the next field at the end of a value's line, where dspy
    does not see it; the marker is moved to a line of its own.

    A reply that still does not parse, for example one that ends after the first output field, is an error
    unless ``parse_retries`` is above zero: the adapter then sends the same request again, up to that many
    times. The repeated request has the format and the streaming of the first one, and it goes past dspy's
    cache, which holds the reply that did not parse.
    """

    def __init__(self, parse_retries: int = 0, **kwargs):
        super().__init__(use_json_adapter_fallback=False, **kwargs)
        self.parse_retries = parse_retries

    def _retry_kwargs(self, lm_kwargs, signature, retries_left):
        from libraries.observability.logger import get_console_logger

        get_console_logger("dspy_language_model").warning(
            f"The model's reply did not parse into {list(signature.output_fields)}; asking again "
            f"(retry {self.parse_retries - retries_left} of {self.parse_retries})"
        )
        return {**lm_kwargs, "cache": False}

    def __call__(self, lm, lm_kwargs, signature, demos, inputs):
        retries_left = self.parse_retries
        while True:
            try:
                return super().__call__(lm, lm_kwargs, signature, demos, inputs)
            except AdapterParseError:
                if retries_left <= 0:
                    raise
                retries_left -= 1
                lm_kwargs = self._retry_kwargs(lm_kwargs, signature, retries_left)

    async def acall(self, lm, lm_kwargs, signature, demos, inputs):
        retries_left = self.parse_retries
        while True:
            try:
                return await super().acall(lm, lm_kwargs, signature, demos, inputs)
            except AdapterParseError:
                if retries_left <= 0:
                    raise
                retries_left -= 1
                lm_kwargs = self._retry_kwargs(lm_kwargs, signature, retries_left)

    def parse(self, signature, completion):
        completion = re.sub(r"[ \t]{2,}#[^\n]*", "", completion)
        completion = re.sub(r'\{"anyOf":[^\n]*\}\n(?=[^\n\[])', "", completion)
        completion = re.sub(r'"\[\[ ## (\w+) ## \]\]"', r'"\1"', completion)
        completion = re.sub(r'\bNoneType\b|\{"anyOf":[^\n]*\}', "None", completion)
        markers = "|".join(map(re.escape, [*signature.output_fields, "completed"]))
        completion = re.sub(rf"(?<=\S)[ \t]*(\[\[ ## (?:{markers}) ## \]\])", r"\n\1", completion)
        for field in signature.output_fields.values():
            for enum_type in _enum_types(field.annotation):
                names = "|".join(map(re.escape, enum_type.__members__))
                completion = re.sub(
                    rf"{enum_type.__name__}(?:\.|\(['\"]?)({names})['\"]?\)?", r"\1", completion
                )
        try:
            return super().parse(signature, completion)
        except AdapterParseError:
            return dspy.JSONAdapter().parse(signature, completion)


class TrackingLM(dspy.LM):
    def __init__(self, *args, **kwargs):
        model_name = args[0] if args else ""
        self.is_lm_studio = "lm_studio" in model_name or "lm-studio" in model_name

        if self.is_lm_studio:
            kwargs.pop("response_format", None)
            self.max_context_window = 128000
        else:
            self.max_context_window = 16384

        super().__init__(*args, **kwargs)
        self.completion_tokens = 0
        self.prompt_tokens = 0
        self.total_tokens = 0
        self.latency_ms = 0
        self.run_logs = []
        self.model_name = model_name

    def __call__(self, *args, **kwargs):
        self.start_run()
        start_time = perf_counter()
        res = super().__call__(*args, **kwargs)
        self.latency_ms = (perf_counter() - start_time) * 1000
        return res

    def start_run(self):
        self.completion_tokens = 0
        self.prompt_tokens = 0
        self.total_tokens = 0
        self.latency_ms = 0

    def _truncate_prompt(self, prompt, max_length=None):
        if prompt is None:
            return None

        # ~4 chars per token
        estimated_tokens = len(prompt) / 4
        max_tokens = max_length or self.max_context_window
        available_tokens = int(max_tokens * 0.8)

        if estimated_tokens > available_tokens:
            truncation_ratio = available_tokens / estimated_tokens
            keep_chars = int(len(prompt) * truncation_ratio)
            return "..." + prompt[-keep_chars:]
        return prompt

    def _truncate_messages(self, messages, max_length=None):
        if not messages:
            return messages

        max_tokens = max_length or self.max_context_window
        available_tokens = int(max_tokens * 0.8)

        total_estimated_tokens = 0
        for msg in messages:
            content = msg.get("content", "")
            total_estimated_tokens += len(content) / 4 + 20

        if total_estimated_tokens <= available_tokens:
            return messages

        result_messages = []

        if messages and messages[0].get("role") == "system":
            result_messages.append(messages[0])
            messages = messages[1:]

        if len(messages) > 4:
            result_messages.extend(messages[-4:])
        else:
            result_messages.extend(messages)

        return result_messages

    def forward(self, prompt=None, messages=None, **kwargs):
        if self.is_lm_studio:
            kwargs.pop("response_format", None)
            if prompt:
                prompt = self._truncate_prompt(prompt, self.max_context_window)
            if messages:
                messages = self._truncate_messages(messages, self.max_context_window)

        token = gateway_token()
        if token:
            kwargs["api_key"] = token
            kwargs["headers"] = run_headers()

        # dspy.LM.forward is unannotated and pyright infers a union that
        # includes litellm's async overload. It is synchronous - the result is a
        # litellm ModelResponse - so the awaitable branch is not reachable here.
        forward_result: Any = super().forward(prompt, messages, **kwargs)
        self.completion_tokens += forward_result.usage.get("completion_tokens", 0)
        self.prompt_tokens += forward_result.usage.get("prompt_tokens", 0)
        self.total_tokens += forward_result.usage.get("total_tokens", 0)
        return forward_result


def dspy_set_language_model(settings, overwrite_cache_enabled: bool | None = None):
    load_dotenv()

    cache_enabled = settings.cache_enabled
    if overwrite_cache_enabled is not None:
        cache_enabled = overwrite_cache_enabled

    language_model = TrackingLM(
        settings.language_model,
        cache=cache_enabled,
        api_base=settings.language_model_api_base
        if settings.language_model_api_base
        else None,
    )

    if hasattr(settings, "max_context_window") and settings.max_context_window:
        language_model.max_context_window = settings.max_context_window

    from libraries.observability.logger import get_console_logger

    logger = get_console_logger("dspy_language_model")
    logger.info(f"Configured language model: {settings.language_model}")
    logger.info(f"Max context window: {language_model.max_context_window}")
    logger.info(f"LM Studio model: {language_model.is_lm_studio}")

    parse_retries = getattr(settings, "language_model_parse_retries", 0)
    logger.info(f"Parse retries: {parse_retries}")

    dspy.configure(lm=language_model, adapter=ChatAdapter(parse_retries=parse_retries))
    dspy.settings.configure(track_usage=True)

    return language_model


if __name__ == "__main__":

    class Settings:
        language_model = "lm_studio/gemma-3-12b-it-qat"
        cache_enabled = False
        language_model_api_base = "http://localhost:1234/v1"
        max_context_window = 128000

    lm = dspy_set_language_model(Settings())

    class ExtractInfo(dspy.Signature):
        """Extract structured information from text."""

        text: str = dspy.InputField()
        title: str = dspy.OutputField()
        headings: list[str] = dspy.OutputField()
        entities: list[dict[str, str]] = dspy.OutputField(
            desc="a list of entities and their metadata"
        )

    module = dspy.Predict(ExtractInfo)

    text = (
        "Apple Inc. announced its latest iPhone 14 today."
        "The CEO, Tim Cook, highlighted its new features in a press release."
    )
    response = module(text=text)

    print("Tokens printed: ", lm.total_tokens, lm.prompt_tokens, lm.completion_tokens)
    print("lm_usage: ", response.get_lm_usage())

    text = (
        "Microsoft Corporation is a technology company based in Redmond, Washington."
        "The company was founded by Bill Gates and Paul Allen in 1975."
    )
    r = module(text=text)

    print("Tokens printed: ", lm.total_tokens, lm.prompt_tokens, lm.completion_tokens)
    print("lm_usage: ", r.get_lm_usage())
