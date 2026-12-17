"""Unit tests for structured audit tracing and secret redaction."""

import json
from modelsentinel.tracing import ExecutionTrace, redact_secrets_from_value


def test_secret_redaction_strings() -> None:
    raw = "My key is sk-1234567890abcdef12345678 and token is Bearer aabbccddeeff11223344"
    cleaned = redact_secrets_from_value(raw)
    assert "sk-[REDACTED]" in cleaned
    assert "Bearer [REDACTED]" in cleaned
    assert "1234567890abcdef" not in cleaned


def test_secret_redaction_dictionaries() -> None:
    data = {
        "user": "alice",
        "api_key": "secret-value-123",
        "nested": {"auth_token": "token-999", "regular": "safe"},
    }
    cleaned = redact_secrets_from_value(data)
    assert cleaned["user"] == "alice"
    assert cleaned["api_key"] == "[REDACTED]"
    assert cleaned["nested"]["auth_token"] == "[REDACTED]"
    assert cleaned["nested"]["regular"] == "safe"


def test_execution_trace_recording_and_export() -> None:
    trace = ExecutionTrace(log_prompts=True, redact_secrets=True)
    trace.record("start", prompt="Hello secret sk-abcdef1234567890abcdef")
    trace.record("model_call", duration_ms=12.5, status="success")

    assert len(trace.events) == 2
    assert "sk-[REDACTED]" in trace.events[0].details["prompt"]

    dumped = trace.to_dict()
    assert dumped["event_count"] == 2
    assert "trace_id" in dumped

    json_str = trace.export_json()
    assert json.loads(json_str)["event_count"] == 2


def test_execution_trace_disabling_prompt_logging() -> None:
    trace = ExecutionTrace(log_prompts=False)
    trace.record("start", prompt="Top secret prompt content")
    assert "prompt" not in trace.events[0].details
