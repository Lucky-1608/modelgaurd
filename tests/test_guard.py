"""Deterministic unit tests for ModelSentinel core harness.

Ensures zero dependency on network access or paid API keys.
"""

import pytest
from pydantic import BaseModel, Field

from modelsentinel.exceptions import AuthenticationError, ProviderError
from modelsentinel.guard import MAX_ALLOWED_RETRIES, guarded_generate
from modelsentinel.providers.mock import MockGenerator
from tests.conftest import ProductAnalysis, UserProfile


def test_valid_json_passes_on_first_attempt():
    """Test 1: Valid JSON passing validation on initial try."""
    raw = '{"name": "Alice Smith", "age": 28, "email": "alice@example.com", "role": "admin"}'
    generator = MockGenerator(responses=[raw])

    result = guarded_generate(
        prompt="Extract user info",
        schema=UserProfile,
        generator=generator,
        max_retries=1,
    )

    assert result.success is True
    assert result.data is not None
    assert result.data.name == "Alice Smith"
    assert result.data.age == 28
    assert result.data.role == "admin"
    assert result.attempts == 1
    assert result.recovered is False
    assert len(result.diagnostics) == 0
    assert result.raw_output == raw
    assert result.elapsed_time >= 0.0


def test_invalid_output_repaired_successfully():
    """Test 2: Invalid output on attempt 1, successfully repaired on attempt 2."""
    attempt_1 = '{"name": "Bob", "age": "not-an-integer", "email": "bob@example.com"}'
    attempt_2 = '{"name": "Bob", "age": 34, "email": "bob@example.com", "role": "member"}'
    generator = MockGenerator(responses=[attempt_1, attempt_2])

    result = guarded_generate(
        prompt="Generate user profile for Bob",
        schema=UserProfile,
        generator=generator,
        max_retries=1,
    )

    assert result.success is True
    assert result.data is not None
    assert result.data.age == 34
    assert result.attempts == 2
    assert result.recovered is True
    assert len(result.history) == 2
    assert result.history[0].success is False
    assert result.history[1].success is True
    # Ensure feedback was sent to attempt 2
    assert "VALIDATION FEEDBACK" in generator.calls[1]["prompt"]
    assert "age" in generator.calls[1]["prompt"]


def test_invalid_output_fails_after_retry_limit():
    """Test 3: Invalid output failing after exhausting retry budget."""
    bad_output_1 = '{"name": "Charlie", "age": 150}'  # age > 120 and missing email
    bad_output_2 = '{"name": "Charlie", "age": 140}'  # still invalid
    generator = MockGenerator(responses=[bad_output_1, bad_output_2])

    result = guarded_generate(
        prompt="Generate user profile",
        schema=UserProfile,
        generator=generator,
        max_retries=1,
    )

    assert result.success is False
    assert result.data is None
    assert result.attempts == 2
    assert result.recovered is False
    assert result.error_type == "VALIDATION_FAILED"
    assert len(result.diagnostics) > 0
    assert result.raw_output == bad_output_2


def test_retry_limits_enforced_strictly():
    """Test 4: Verify retry limits: max_retries=1 yields at most 2 model calls."""
    always_bad = '{"name": "Persistent Error"}'
    generator = MockGenerator(responses=[always_bad])

    # max_retries=1 => 2 calls
    result = guarded_generate(
        prompt="Test prompt",
        schema=UserProfile,
        generator=generator,
        max_retries=1,
    )
    assert generator.call_count == 2
    assert result.attempts == 2

    generator.reset()
    # max_retries=0 => 1 call (baseline)
    result_zero = guarded_generate(
        prompt="Test prompt",
        schema=UserProfile,
        generator=generator,
        max_retries=0,
    )
    assert generator.call_count == 1
    assert result_zero.attempts == 1

    # Safe upper boundary check
    with pytest.raises(ValueError) as exc:
        guarded_generate(
            prompt="Test",
            schema=UserProfile,
            generator=generator,
            max_retries=MAX_ALLOWED_RETRIES + 1,
        )
    assert f"safe limit of {MAX_ALLOWED_RETRIES}" in str(exc.value)

    # Negative check
    with pytest.raises(ValueError):
        guarded_generate(prompt="Test", schema=UserProfile, generator=generator, max_retries=-1)


def test_malformed_json_handling():
    """Test 5: Malformed JSON handled gracefully without crashing."""
    malformed_output = '{"broken json: true, '
    generator = MockGenerator(responses=[malformed_output])

    result = guarded_generate(
        prompt="Generate data",
        schema=UserProfile,
        generator=generator,
        max_retries=1,
    )

    assert result.success is False
    assert result.error_type == "MALFORMED_JSON"
    assert result.attempts == 2
    assert any("delimiters" in d.message or "Malformed" in d.message for d in result.diagnostics)


def test_missing_required_fields():
    """Test 6: Missing required fields are diagnosed specifically."""
    # missing email and age
    partial_output = '{"name": "Diana"}'
    generator = MockGenerator(responses=[partial_output])

    result = guarded_generate(
        prompt="Generate user profile",
        schema=UserProfile,
        generator=generator,
        max_retries=0,
    )

    assert result.success is False
    paths = [d.path for d in result.diagnostics]
    assert "age" in paths
    assert "email" in paths
    assert any(d.error_type == "missing" for d in result.diagnostics)


def test_empty_model_response():
    """Test 7: Empty or whitespace-only model responses."""
    generator = MockGenerator(responses=["", "   \n\t  "])

    result = guarded_generate(
        prompt="Generate user profile",
        schema=UserProfile,
        generator=generator,
        max_retries=1,
    )

    assert result.success is False
    assert result.error_type == "MALFORMED_JSON"
    assert "Empty response" in result.diagnostics[0].message
    assert result.attempts == 2


def test_provider_network_errors_handled():
    """Test 8: Provider network / runtime errors handled as structured failure."""
    generator = MockGenerator(responses=[ConnectionError("Connection to model service timed out")])

    result = guarded_generate(
        prompt="Generate user profile",
        schema=UserProfile,
        generator=generator,
        max_retries=1,
    )

    assert result.success is False
    assert result.error_type == "PROVIDER_ERROR"
    assert "Connection to model service timed out" in result.error_message


def test_authentication_error_fails_immediately_without_retrying():
    """Test non-retryable authentication error aborts without burning retries."""
    auth_err = AuthenticationError("Invalid API key provided")
    generator = MockGenerator(responses=[auth_err, "should not be called"])

    result = guarded_generate(
        prompt="Generate user profile",
        schema=UserProfile,
        generator=generator,
        max_retries=3,
    )

    assert result.success is False
    assert result.error_type == "AUTHENTICATION_ERROR"
    assert result.attempts == 1  # Did NOT burn all 3 retries
    assert generator.call_count == 1


def test_callable_generator_support():
    """Test that a plain Python callable function works seamlessly as a generator."""
    def simple_generator(prompt: str) -> str:
        return '{"product_id": "P101", "sentiment": "positive", "rating": 4.5, "features": ["fast"], "recommended": true}'

    result = guarded_generate(
        prompt="Review product P101",
        schema=ProductAnalysis,
        generator=simple_generator,
        max_retries=0,
    )

    assert result.success is True
    assert result.data.product_id == "P101"
    assert result.data.rating == 4.5


def test_no_api_key_required_in_environment():
    """Test 10: Verify unit tests execute deterministically without any API key set."""
    import os
    # Temporarily ensure OPENAI_API_KEY is not set
    old_key = os.environ.pop("OPENAI_API_KEY", None)
    try:
        raw = '{"name": "Offline User", "age": 30, "email": "offline@test.local", "role": "guest"}'
        gen = MockGenerator(responses=[raw])
        res = guarded_generate("prompt", UserProfile, gen)
        assert res.success is True
    finally:
        if old_key is not None:
            os.environ["OPENAI_API_KEY"] = old_key
