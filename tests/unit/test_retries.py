"""Unit tests for bounded retries and repair prompt formatting."""

from modelsentinel.errors import AuthenticationError, PolicyViolationError, SchemaValidationError
from modelsentinel.retries import RetryConfig, construct_repair_prompt
from modelsentinel.schemas import ValidationDiagnostic


def test_retry_config_defaults() -> None:
    cfg = RetryConfig()
    assert cfg.max_retries == 1
    assert cfg.is_retryable(SchemaValidationError("invalid")) is True
    assert cfg.is_retryable(AuthenticationError("bad key")) is False
    assert cfg.is_retryable(PolicyViolationError("denied")) is False


def test_construct_repair_prompt() -> None:
    diags = [
        ValidationDiagnostic(path="age", message="Input should be a valid integer", error_type="int_parsing", input_value="thirty"),
        ValidationDiagnostic(path="email", message="Field required", error_type="missing"),
    ]
    prompt = construct_repair_prompt(
        original_prompt="Extract user",
        raw_output='{"age": "thirty"}',
        diagnostics=diags,
    )
    assert "Field 'age'" in prompt
    assert "Field 'email'" in prompt
    assert "Previous invalid output" in prompt
    assert "ONLY valid JSON" in prompt
