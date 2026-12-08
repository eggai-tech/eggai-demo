from libraries.core.config import BaseAgentConfig


class Settings(BaseAgentConfig):
    app_name: str = "test_agent"
    prometheus_metrics_port: int = 9999


def test_tracing_disabled_clears_endpoint(monkeypatch):
    monkeypatch.setenv("TRACING_ENABLED", "false")
    assert Settings().otel_endpoint == ""


def test_tracing_enabled_keeps_endpoint(monkeypatch):
    monkeypatch.setenv("TRACING_ENABLED", "true")
    monkeypatch.setenv("OTEL_ENDPOINT", "http://collector:4318")
    assert Settings().otel_endpoint == "http://collector:4318"


def test_parse_retries_default_to_none():
    assert Settings().language_model_parse_retries == 0


def test_parse_retries_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("LANGUAGE_MODEL_PARSE_RETRIES", "2")
    assert Settings().language_model_parse_retries == 2
