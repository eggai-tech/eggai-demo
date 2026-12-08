"""Tests for DSPy language model configuration."""

import enum
from typing import Any, Literal
from unittest.mock import Mock, patch

import dspy
import litellm
import pytest
from dspy.utils.exceptions import AdapterParseError

from libraries.ml.dspy import (
    ChatAdapter,
    TrackingLM,
    dspy_set_language_model,
)


class UnparseableLM(dspy.BaseLM):
    """Answers without dspy's field markers, so every adapter parse fails."""

    def __init__(self):
        super().__init__(model="fake")
        self.calls = 0

    def forward(self, prompt=None, messages=None, **kwargs):
        self.calls += 1
        return litellm.ModelResponse(
            choices=[{"message": {"content": "no field markers here"}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )


CUT_AFTER_REASONING = "[[ ## reasoning ## ]]\nThe record has the answer. I will give it in the required format."
COMPLETE = "[[ ## reasoning ## ]]\nThe record has the answer.\n\n[[ ## answer ## ]]\nPaid\n\n[[ ## completed ## ]]"


class ScriptedLM(dspy.BaseLM):
    """Answers with the given completions in turn, the last one for every further call."""

    def __init__(self, *completions):
        super().__init__(model="fake")
        self.completions = completions
        self.kwargs_seen = []

    def forward(self, prompt=None, messages=None, **kwargs):
        self.kwargs_seen.append(kwargs)
        content = self.completions[min(len(self.kwargs_seen), len(self.completions)) - 1]
        return litellm.ModelResponse(
            choices=[{"message": {"content": content}, "finish_reason": "stop"}],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    async def aforward(self, prompt=None, messages=None, **kwargs):
        return self.forward(prompt, messages, **kwargs)


def test_a_reply_cut_after_the_first_field_is_asked_again():
    lm = ScriptedLM(CUT_AFTER_REASONING, COMPLETE)
    with dspy.context(lm=lm, adapter=ChatAdapter(parse_retries=1)):
        prediction = dspy.ChainOfThought("question -> answer")(question="status?")

    assert prediction.answer == "Paid"
    assert len(lm.kwargs_seen) == 2


def test_the_repeated_request_goes_past_the_cache():
    lm = ScriptedLM(CUT_AFTER_REASONING, COMPLETE)
    with dspy.context(lm=lm, adapter=ChatAdapter(parse_retries=1)):
        dspy.ChainOfThought("question -> answer")(question="status?")

    first, second = lm.kwargs_seen
    assert first.get("cache") is not False
    assert second["cache"] is False


def test_the_adapter_gives_up_after_its_retries():
    lm = ScriptedLM(CUT_AFTER_REASONING)
    with dspy.context(lm=lm, adapter=ChatAdapter(parse_retries=2)), pytest.raises(AdapterParseError):
        dspy.ChainOfThought("question -> answer")(question="status?")

    assert len(lm.kwargs_seen) == 3


def test_without_retries_a_cut_reply_is_one_call():
    lm = ScriptedLM(CUT_AFTER_REASONING, COMPLETE)
    with dspy.context(lm=lm, adapter=ChatAdapter()), pytest.raises(AdapterParseError):
        dspy.ChainOfThought("question -> answer")(question="status?")

    assert len(lm.kwargs_seen) == 1


@pytest.mark.asyncio
async def test_an_async_call_is_asked_again():
    lm = ScriptedLM(CUT_AFTER_REASONING, COMPLETE)
    with dspy.context(lm=lm, adapter=ChatAdapter(parse_retries=1)):
        prediction = await dspy.ChainOfThought("question -> answer").acall(question="status?")

    assert prediction.answer == "Paid"
    assert len(lm.kwargs_seen) == 2


class Route(enum.StrEnum):
    BillingAgent = "BillingAgent"
    PolicyAgent = "PolicyAgent"


class RouteSignature(dspy.Signature):
    question: str = dspy.InputField()
    route: Route = dspy.OutputField()
    fallback: Route | None = dspy.OutputField()


@pytest.mark.parametrize(
    "spelling",
    [
        "BillingAgent",
        "Route.BillingAgent",
        "Route('BillingAgent')",
        'Route("BillingAgent")',
        "BillingAgent        # note: the value you produce must be one of: BillingAgent; PolicyAgent",
    ],
)
def test_lenient_adapter_accepts_enum_spellings(spelling):
    completion = f"[[ ## route ## ]]\n{spelling}\n\n[[ ## fallback ## ]]\nRoute.PolicyAgent\n\n[[ ## completed ## ]]"
    parsed = ChatAdapter().parse(RouteSignature, completion)
    assert parsed["route"] is Route.BillingAgent
    assert parsed["fallback"] is Route.PolicyAgent


def test_lenient_adapter_reads_fields_answered_as_json():
    completion = (
        '```json\n{"route": "BillingAgent", "fallback": "PolicyAgent", "completed": true}\n```'
    )
    parsed = ChatAdapter().parse(RouteSignature, completion)
    assert parsed["route"] is Route.BillingAgent
    assert parsed["fallback"] is Route.PolicyAgent


class CategorySignature(dspy.Signature):
    question: str = dspy.InputField()
    category: Literal["auto", "home"] | None = dspy.OutputField()
    reference: str | None = dspy.OutputField()


SCHEMA = '{"anyOf": [{"type": "string", "enum": ["auto", "home"]}, {"type": "null"}]}'


@pytest.mark.parametrize(
    "category, reference, expected",
    [
        (f"home        # note: the value you produce must adhere to the JSON schema: {SCHEMA}", "NoneType", "home"),
        ("home        # The policy category is home based on the observation.", "None", "home"),
        (SCHEMA, "NoneType", None),
        (f"{SCHEMA}\nhome", "None", "home"),
    ],
)
def test_lenient_adapter_strips_echoed_notes_and_schemas(category, reference, expected):
    completion = f"[[ ## category ## ]]\n{category}\n[[ ## reference ## ]]\n{reference}\n\n[[ ## completed ## ]]"
    parsed = ChatAdapter().parse(CategorySignature, completion)
    assert parsed["category"] == expected


def test_lenient_adapter_reads_json_keyed_by_field_markers():
    completion = f'```json\n{{"[[ ## category ## ]]": {SCHEMA},\n"[[ ## reference ## ]]": "Section 3.1"}}\n```'
    parsed = ChatAdapter().parse(CategorySignature, completion)
    assert parsed == {"category": None, "reference": "Section 3.1"}


class StepSignature(dspy.Signature):
    question: str = dspy.InputField()
    next_thought: str = dspy.OutputField()
    next_tool_name: Literal["get_claim_status", "finish"] = dspy.OutputField()
    next_tool_args: dict[str, Any] = dspy.OutputField()


def test_lenient_adapter_reads_markers_written_at_the_end_of_a_value():
    completion = (
        "[[ ## next_thought ## ]]\n"
        "The user gave a claim number, so I can check the claim status with the tool. [[ ## next_tool_name ## ]]\n"
        "get_claim_status [[ ## next_tool_args ## ]]\n"
        '{"claim_number": "1001"} [[ ## completed ## ]]'
    )
    parsed = ChatAdapter().parse(StepSignature, completion)
    assert parsed == {
        "next_thought": "The user gave a claim number, so I can check the claim status with the tool.",
        "next_tool_name": "get_claim_status",
        "next_tool_args": {"claim_number": "1001"},
    }


def test_lenient_adapter_keeps_a_marker_of_no_output_field_inside_a_value():
    completion = (
        "[[ ## next_thought ## ]]\nThe reply format ends with [[ ## done ## ]] in some systems.\n\n"
        "[[ ## next_tool_name ## ]]\nfinish\n\n[[ ## next_tool_args ## ]]\n{}\n\n[[ ## completed ## ]]"
    )
    parsed = ChatAdapter().parse(StepSignature, completion)
    assert parsed["next_thought"] == "The reply format ends with [[ ## done ## ]] in some systems."


def test_lenient_adapter_still_rejects_unknown_members():
    completion = "[[ ## route ## ]]\nRoute.ClaimsAgent\n\n[[ ## fallback ## ]]\nNone\n\n[[ ## completed ## ]]"
    with pytest.raises(AdapterParseError):
        ChatAdapter().parse(RouteSignature, completion)


class TestTrackingLM:
    """Test the TrackingLM class."""

    @patch("dspy.LM.__init__")
    def test_tracking_lm_initialization(self, mock_super_init):
        """Test TrackingLM initialization."""
        mock_super_init.return_value = None

        # Test regular model
        lm = TrackingLM("openai/gpt-4")
        assert lm.model_name == "openai/gpt-4"
        assert lm.is_lm_studio is False
        assert lm.max_context_window == 16384
        assert lm.completion_tokens == 0
        assert lm.prompt_tokens == 0
        assert lm.total_tokens == 0

    @patch("dspy.LM.__init__")
    def test_tracking_lm_lm_studio(self, mock_super_init):
        """Test TrackingLM with LM Studio model."""
        mock_super_init.return_value = None

        # Test LM Studio model
        lm = TrackingLM("lm_studio/model", response_format="json")
        assert lm.is_lm_studio is True
        assert lm.max_context_window == 128000
        # response_format should be removed for LM Studio
        _, kwargs = mock_super_init.call_args
        assert "response_format" not in kwargs

    def test_truncate_prompt(self):
        """Test prompt truncation."""
        with patch("dspy.LM.__init__", return_value=None):
            lm = TrackingLM("test-model")
            lm.max_context_window = 100

            # Test no truncation needed
            short_prompt = "Short prompt"
            assert lm._truncate_prompt(short_prompt) == short_prompt

            # Test truncation needed (assuming 4 chars per token)
            # 100 tokens * 0.8 = 80 tokens available * 4 chars = 320 chars
            long_prompt = "x" * 400
            truncated = lm._truncate_prompt(long_prompt)
            assert truncated.startswith("...")
            assert len(truncated) < len(long_prompt)

            # Test None prompt
            assert lm._truncate_prompt(None) is None

    def test_truncate_messages(self):
        """Test messages truncation."""
        with patch("dspy.LM.__init__", return_value=None):
            lm = TrackingLM("test-model")
            lm.max_context_window = 100

            # Test short messages
            messages = [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hello"},
            ]
            assert lm._truncate_messages(messages) == messages

            # Test long messages that need truncation
            long_messages = [
                {"role": "system", "content": "System message"},
                {"role": "user", "content": "x" * 200},
                {"role": "assistant", "content": "x" * 200},
                {"role": "user", "content": "x" * 200},
                {"role": "assistant", "content": "x" * 200},
                {"role": "user", "content": "Latest message"},
            ]
            truncated = lm._truncate_messages(long_messages)
            # Should keep system message and recent messages
            assert truncated[0]["role"] == "system"
            assert len(truncated) <= len(long_messages)

    @patch("dspy.settings")
    @patch("dspy.configure")
    @patch("libraries.ml.dspy.language_model.load_dotenv")
    def test_dspy_set_language_model_basic(self, mock_load_dotenv, mock_configure, mock_dspy_settings):
        """Test basic language model setup."""
        # Create mock settings
        mock_settings = Mock()
        mock_settings.language_model = "openai/gpt-4"
        mock_settings.cache_enabled = True
        mock_settings.language_model_api_base = None

        # Mock TrackingLM by patching the class
        with patch("libraries.ml.dspy.language_model.TrackingLM") as mock_tracking_lm:
            mock_lm_instance = Mock()
            mock_tracking_lm.return_value = mock_lm_instance

            # Call function
            result = dspy_set_language_model(mock_settings)

            # Verify
            mock_load_dotenv.assert_called_once()
            mock_tracking_lm.assert_called_once_with(
                "openai/gpt-4",
                cache=True,
                api_base=None
            )
            configure_kwargs = mock_configure.call_args.kwargs
            assert configure_kwargs["lm"] is mock_lm_instance
            assert isinstance(configure_kwargs["adapter"], ChatAdapter)
            assert configure_kwargs["adapter"].use_json_adapter_fallback is False
            mock_dspy_settings.configure.assert_called_once_with(track_usage=True)
            assert result is mock_lm_instance

    @patch("dspy.settings")
    @patch("dspy.configure")
    @patch("libraries.ml.dspy.language_model.TrackingLM")
    def test_dspy_set_language_model_passes_the_parse_retries(self, mock_tracking_lm, mock_configure, mock_dspy_settings):
        mock_settings = Mock(language_model="openai/gpt-4", cache_enabled=False, language_model_api_base=None)
        mock_settings.language_model_parse_retries = 2

        dspy_set_language_model(mock_settings)

        assert mock_configure.call_args.kwargs["adapter"].parse_retries == 2

    def test_parse_failure_makes_a_single_lm_call(self):
        """A parse failure must not trigger dspy's hidden JSONAdapter regeneration."""
        settings = Mock(language_model="openai/gpt-4o-mini", cache_enabled=False, language_model_api_base=None)
        settings.max_context_window = None
        settings.language_model_parse_retries = 0
        dspy_set_language_model(settings)

        lm = UnparseableLM()
        with dspy.context(lm=lm), pytest.raises(AdapterParseError):
            dspy.Predict("question -> answer")(question="hi")

        assert lm.calls == 1

    @patch("dspy.settings")
    @patch("dspy.configure")
    @patch("libraries.ml.dspy.language_model.TrackingLM")
    def test_dspy_set_language_model_with_cache_control(self, mock_tracking_lm, mock_configure, mock_dspy_settings):
        """Test language model setup with cache control."""
        mock_settings = Mock()
        mock_settings.language_model = "anthropic/claude-3"
        mock_settings.cache_enabled = True
        mock_settings.language_model_api_base = None

        mock_lm_instance = Mock()
        mock_tracking_lm.return_value = mock_lm_instance

        # Test with cache enabled override
        dspy_set_language_model(mock_settings, overwrite_cache_enabled=True)

        call_args = mock_tracking_lm.call_args
        assert call_args[1]["cache"] is True

        # Test with cache disabled override
        dspy_set_language_model(mock_settings, overwrite_cache_enabled=False)

        call_args = mock_tracking_lm.call_args
        assert call_args[1]["cache"] is False

    @patch("dspy.settings")
    @patch("dspy.configure")
    @patch("libraries.ml.dspy.language_model.TrackingLM")
    def test_dspy_set_language_model_with_api_base(self, mock_tracking_lm, mock_configure, mock_dspy_settings):
        """Test language model setup with custom API base."""
        mock_settings = Mock()
        mock_settings.language_model = "lm_studio/model"
        mock_settings.cache_enabled = False
        mock_settings.language_model_api_base = "http://localhost:1234/v1"

        mock_lm_instance = Mock()
        mock_tracking_lm.return_value = mock_lm_instance

        dspy_set_language_model(mock_settings)

        mock_tracking_lm.assert_called_once_with(
            "lm_studio/model",
            cache=False,
            api_base="http://localhost:1234/v1"
        )

    @patch("dspy.settings")
    @patch("dspy.configure")
    @patch("libraries.ml.dspy.language_model.TrackingLM")
    def test_dspy_set_language_model_with_max_context(self, mock_tracking_lm, mock_configure, mock_dspy_settings):
        """Test language model setup with max context window."""
        mock_settings = Mock()
        mock_settings.language_model = "openai/gpt-4"
        mock_settings.cache_enabled = True
        mock_settings.language_model_api_base = None
        mock_settings.max_context_window = 32000

        mock_lm_instance = Mock()
        mock_tracking_lm.return_value = mock_lm_instance

        dspy_set_language_model(mock_settings)

        # Verify max_context_window was set
        assert mock_lm_instance.max_context_window == 32000

    @patch("libraries.ml.dspy.language_model.TrackingLM")
    def test_dspy_set_language_model_error_handling(self, mock_tracking_lm):
        """Test error handling in language model setup."""
        mock_settings = Mock()
        mock_settings.language_model = "invalid/model"
        mock_settings.cache_enabled = True
        mock_settings.language_model_api_base = None

        # Simulate error when creating TrackingLM
        mock_tracking_lm.side_effect = Exception("Invalid model")

        with pytest.raises(Exception) as exc_info:
            dspy_set_language_model(mock_settings)

        assert "Invalid model" in str(exc_info.value)

    @patch("dspy.settings")
    @patch("dspy.configure")
    @patch("libraries.observability.logger.get_console_logger")
    @patch("libraries.ml.dspy.language_model.TrackingLM")
    def test_dspy_set_language_model_logging(self, mock_tracking_lm, mock_get_logger, mock_configure, mock_dspy_settings):
        """Test logging in language model setup."""
        mock_settings = Mock()
        mock_settings.language_model = "openai/gpt-4"
        mock_settings.cache_enabled = True
        mock_settings.language_model_api_base = None

        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger

        mock_lm_instance = Mock()
        mock_lm_instance.max_context_window = 16384
        mock_lm_instance.is_lm_studio = False
        mock_tracking_lm.return_value = mock_lm_instance

        dspy_set_language_model(mock_settings)

        # Verify logger was created
        mock_get_logger.assert_called_once_with("dspy_language_model")

        # Verify logging was called
        assert mock_logger.info.called
        # At least some info should be logged
        assert mock_logger.info.call_count >= 1


class TestDspySetLanguageModelExtras:
    """Additional tests for the dspy_set_language_model module."""

    @patch("dspy.LM.forward")
    def test_tracking_lm_forward(self, mock_forward):
        """Test TrackingLM forward method tracks usage."""
        with patch("dspy.LM.__init__", return_value=None):
            lm = TrackingLM("test-model")

            # Mock forward result
            mock_result = Mock()
            mock_result.usage = {
                "completion_tokens": 50,
                "prompt_tokens": 100,
                "total_tokens": 150
            }
            mock_forward.return_value = mock_result

            # Call forward
            result = lm.forward("test prompt")

            # Verify usage tracking
            assert lm.completion_tokens == 50
            assert lm.prompt_tokens == 100
            assert lm.total_tokens == 150
            assert result == mock_result

    @patch("dspy.LM.__call__")
    @patch("libraries.ml.dspy.language_model.perf_counter")
    def test_tracking_lm_call_latency(self, mock_perf_counter, mock_call):
        """Test TrackingLM tracks latency."""
        with patch("dspy.LM.__init__", return_value=None):
            lm = TrackingLM("test-model")

            # Mock timing
            mock_perf_counter.side_effect = [1.0, 1.5]  # 500ms difference
            mock_call.return_value = "result"

            # Call the LM
            result = lm("test prompt")

            # Verify latency tracking
            assert lm.latency_ms == 500.0
            assert result == "result"
