"""Unit tests for the OpenAI-compatible model provider adapter."""

import os
from unittest.mock import MagicMock, patch
import pytest

import openai
from modelsentinel.exceptions import AuthenticationError, ProviderError
from modelsentinel.providers.openai_adapter import OpenAIAdapter, _mask_secret


def test_mask_secret():
    """Verify secrets are masked to prevent accidental leakage in logs/UI."""
    assert _mask_secret(None) == "[NOT SET]"
    assert _mask_secret("") == "[NOT SET]"
    assert _mask_secret("12345") == "****"
    masked = _mask_secret("sk-proj-1234567890abcdef")
    assert "sk-" in masked
    assert "cdef" in masked
    assert "1234567890" not in masked


def test_repr_never_leaks_api_key():
    """Verify adapter repr masks the API key."""
    adapter = OpenAIAdapter(api_key="sk-secret-12345-very-private-key", model="gpt-4o-mini")
    representation = repr(adapter)
    assert "sk-secret-12345-very-private-key" not in representation
    assert "gpt-4o-mini" in representation
    assert "api_key='sk-...-key'" in representation or "..." in representation


def test_missing_api_key_raises_authentication_error():
    """Verify unconfigured adapter raises AuthenticationError on generate."""
    # Ensure env var is absent for this test
    with patch.dict(os.environ, {}, clear=True):
        adapter = OpenAIAdapter(api_key=None, base_url=None)
        assert adapter.is_configured is False
        with pytest.raises(AuthenticationError) as exc_info:
            adapter.generate("Hello world")
        assert "API key is missing" in str(exc_info.value)


def test_successful_generation_with_mocked_client():
    """Verify successful response parsing with mocked OpenAI client."""
    adapter = OpenAIAdapter(api_key="sk-test-key", model="gpt-4o-mini")

    mock_choice = MagicMock()
    mock_choice.message.content = '{"greeting": "hello"}'
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response
    adapter._client = mock_client

    result = adapter.generate("Say hello in JSON")
    assert result == '{"greeting": "hello"}'
    mock_client.chat.completions.create.assert_called_once()
    args, kwargs = mock_client.chat.completions.create.call_args
    assert kwargs["model"] == "gpt-4o-mini"
    assert kwargs["temperature"] == 0.0
    assert kwargs["messages"] == [{"role": "user", "content": "Say hello in JSON"}]


def test_openai_authentication_error_mapping():
    """Verify openai.AuthenticationError is mapped to ModelSentinel AuthenticationError."""
    adapter = OpenAIAdapter(api_key="sk-invalid-key")
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = openai.AuthenticationError(
        message="Incorrect API key",
        response=MagicMock(status_code=401),
        body={"error": {"message": "Incorrect API key"}},
    )
    adapter._client = mock_client

    with pytest.raises(AuthenticationError) as exc:
        adapter.generate("Hello")
    assert "Authentication failed" in str(exc.value)
    assert exc.value.is_retryable is False


def test_openai_rate_limit_error_mapping():
    """Verify openai.RateLimitError is mapped to retryable ProviderError."""
    adapter = OpenAIAdapter(api_key="sk-test-key")
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = openai.RateLimitError(
        message="Rate limit reached",
        response=MagicMock(status_code=429),
        body={},
    )
    adapter._client = mock_client

    with pytest.raises(ProviderError) as exc:
        adapter.generate("Hello")
    assert "Rate limit exceeded" in str(exc.value)
    assert exc.value.is_retryable is True
    assert exc.value.status_code == 429


def test_env_example_file_exists_and_safe():
    """Verify .env.example exists, specifies placeholders and no real secrets."""
    assert os.path.exists(".env.example")
    with open(".env.example", "r", encoding="utf-8") as f:
        content = f.read()

    assert "OPENAI_API_KEY=" in content
    assert "your-api-key-here" in content
    assert "sk-" not in content  # no real secret prefix


def test_base_url_normalization_ollama():
    """Verify base_url normalization auto-fixes common Ollama endpoint formats."""
    adapter_cloud = OpenAIAdapter(api_key="key", base_url="https://api.ollama.com/v1")
    assert adapter_cloud.base_url == "https://ollama.com/v1"

    adapter_local = OpenAIAdapter(api_key="key", base_url="http://localhost:11434")
    assert adapter_local.base_url == "http://localhost:11434/v1"


def test_openai_405_method_not_allowed_mapping():
    """Verify 405 Method Not Allowed error maps to helpful non-retryable ProviderError."""
    adapter = OpenAIAdapter(api_key="test-key", base_url="https://api.ollama.com/v1")
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = openai.APIStatusError(
        message="Method Not Allowed",
        response=MagicMock(status_code=405),
        body={"error": {"message": "Method Not Allowed"}},
    )
    adapter._client = mock_client

    with pytest.raises(ProviderError) as exc:
        adapter.generate("Hello")
    assert "405 Method Not Allowed" in str(exc.value)
    assert exc.value.is_retryable is False
    assert exc.value.status_code == 405


def test_openai_404_not_found_mapping():
    """Verify 404 Not Found error includes server message and model hint."""
    adapter = OpenAIAdapter(api_key="test-key", base_url="https://ollama.com/v1", model="gemma2")
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = openai.APIStatusError(
        message='model "gemma2" not found',
        response=MagicMock(status_code=404),
        body={"error": {"message": 'model "gemma2" not found'}},
    )
    adapter._client = mock_client

    with pytest.raises(ProviderError) as exc:
        adapter.generate("Hello")
    assert "404 Not Found" in str(exc.value)
    assert 'model "gemma2" not found' in str(exc.value)
    assert exc.value.is_retryable is False
    assert exc.value.status_code == 404
