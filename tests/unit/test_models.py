"""Unit tests for ModelSentinel models and adapters."""

import pytest
from modelsentinel.errors import AuthenticationError, ModelAdapterError
from modelsentinel.models import (
    MockAdapter,
    ModelAdapter,
    OpenAIAdapter,
    mask_secret,
)


def test_mock_adapter_implements_protocol() -> None:
    """MockAdapter must conform to ModelAdapter protocol."""
    adapter = MockAdapter(["output"])
    assert isinstance(adapter, ModelAdapter)


def test_mock_adapter_deterministic_sequence() -> None:
    """MockAdapter returns canned responses in order."""
    adapter = MockAdapter(["resp1", "resp2", "resp3"])
    messages = [{"role": "user", "content": "hello"}]

    assert adapter.generate(messages) == "resp1"
    assert adapter.generate(messages) == "resp2"
    assert adapter.generate(messages) == "resp3"
    assert adapter.call_count == 3
    # Check default response on exhaustion
    assert adapter.generate(messages) == "{}"


def test_mock_adapter_exception_raising() -> None:
    """MockAdapter can raise simulated provider exceptions."""
    adapter = MockAdapter([AuthenticationError("Invalid API key")])
    with pytest.raises(AuthenticationError, match="Invalid API key"):
        adapter.generate([{"role": "user", "content": "hi"}])
    assert adapter.call_count == 1
    assert adapter.call_history[0].error == "Invalid API key"


def test_mock_adapter_dynamic_callable() -> None:
    """MockAdapter supports dynamic callable handlers."""
    def echo_handler(msgs: list[dict[str, str]]) -> str:
        return f"Echo: {msgs[-1]['content']}"

    adapter = MockAdapter([echo_handler])
    res = adapter.generate([{"role": "user", "content": "testing 123"}])
    assert res == "Echo: testing 123"


def test_mask_secret_utility() -> None:
    """mask_secret redacts API keys safely."""
    assert mask_secret(None) == "[NOT SET]"
    assert mask_secret("") == "[NOT SET]"
    assert mask_secret("short") == "sk-***"
    assert mask_secret("sk-1234567890abcdef12345678") == "sk-...5678"


def test_openai_adapter_repr_never_leaks_api_key() -> None:
    """OpenAIAdapter __repr__ must NEVER leak the secret key."""
    adapter = OpenAIAdapter(api_key="sk-supersecretkey123456789")
    repr_str = repr(adapter)
    assert "sk-supersecretkey123456789" not in repr_str
    assert "sk-...6789" in repr_str


def test_openai_adapter_missing_api_key_raises() -> None:
    """Instantiating OpenAIAdapter without API key raises AuthenticationError."""
    with pytest.raises(AuthenticationError, match="OpenAI API key missing"):
        OpenAIAdapter(api_key="")
