"""What an agent presents to the AI gateway on every model and tool call: a bearer token and the run
(trace, user message id). The bearer is one of two. With GATEWAY_TOKEN_FILE set, it is the pod's projected
ServiceAccount token, read from that file on each call because the kubelet rotates it, so the gateway
knows the agent by its ServiceAccount. Otherwise it is a Keycloak token for the gateway's audience,
exchanged once per run from the user's token, so it names the agent (azp) and the user it acts for."""

import os
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

TOKEN_FILE_ENV = "GATEWAY_TOKEN_FILE"


@dataclass(frozen=True)
class Run:
    gateway_token: str
    traceparent: str
    run_id: str


run_var: ContextVar[Run | None] = ContextVar("run", default=None)


def gateway_token() -> str:
    token_file = os.environ.get(TOKEN_FILE_ENV, "")
    if token_file:
        return Path(token_file).read_text().strip()
    run = run_var.get()
    return run.gateway_token if run else ""


def run_headers() -> dict[str, str]:
    run = run_var.get()
    if run is None:
        return {}
    return {"traceparent": run.traceparent, "x-eggai-foundry-run": run.run_id}
