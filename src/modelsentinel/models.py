"""Model adapter contract and implementations for ModelSentinel."""

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

from modelsentinel.errors import (
    AuthenticationError,
    ModelAdapterError,
    ProviderNetworkError,
    RateLimitError,
)


@runtime_checkable
class ModelAdapter(Protocol):
    """Protocol defining the interface for language model providers.
    
    The contract is deliberately minimal: receives normalized chat messages,
    returns raw text output. Specific provider response objects must never leak
    into the ModelSentinel runtime.
    """

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        """Return raw model output string."""
        ...


@runtime_checkable
class AsyncModelAdapter(Protocol):
    """Protocol defining the asynchronous interface for language model providers."""

    async def agenerate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        """Return raw model output string asynchronously."""
        ...


@dataclass
class AdapterCallRecord:
    """Record of an invocation sent to an adapter."""

    messages: list[dict[str, str]]
    temperature: float
    kwargs: dict[str, Any]
    response: str = ""
    error: str | None = None


class MockAdapter:
    """Deterministic mock adapter for hermetic testing and reproducible benchmarks.
    
    Does not require API keys or network access. Supports canned string responses,
    exceptions to simulate provider failures, or dynamic callables.
    """

    def __init__(
        self,
        responses: Sequence[str | Exception | Callable[[list[dict[str, str]]], str]] | None = None,
        *,
        default_response: str = "{}",
    ) -> None:
        self._responses: list[str | Exception | Callable[[list[dict[str, str]]], str]] = (
            list(responses) if responses is not None else []
        )
        self.default_response = default_response
        self.call_history: list[AdapterCallRecord] = []
        self._call_index: int = 0

    def add_response(
        self, response: str | Exception | Callable[[list[dict[str, str]]], str]
    ) -> None:
        """Enqueue another response into the mock sequence."""
        self._responses.append(response)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        """Generate output from the canned queue or fallback callable."""
        record = AdapterCallRecord(
            messages=[dict(m) for m in messages],
            temperature=temperature,
            kwargs=dict(kwargs),
        )
        self.call_history.append(record)

        if self._call_index < len(self._responses):
            item = self._responses[self._call_index]
            self._call_index += 1
        else:
            item = self.default_response

        if isinstance(item, Exception):
            record.error = str(item)
            raise item
        elif callable(item):
            try:
                res = item(messages)
                record.response = res
                return res
            except Exception as exc:
                record.error = str(exc)
                raise
        else:
            record.response = item
            return item

    async def agenerate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        """Asynchronously generate output from the canned queue or fallback callable."""
        return self.generate(messages, temperature=temperature, **kwargs)

    @property
    def call_count(self) -> int:
        """Return total number of invocations."""
        return len(self.call_history)

    def reset(self) -> None:
        """Reset call history and response pointer."""
        self.call_history.clear()
        self._call_index = 0


def mask_secret(secret: str | None) -> str:
    """Safely mask a secret key for display and logging."""
    if not secret:
        return "[NOT SET]"
    if len(secret) <= 8:
        return "sk-***"
    return f"{secret[:3]}...{secret[-4:]}"


class OpenAIAdapter:
    """Production adapter for OpenAI-compatible LLM endpoints.
    
    Protects credentials, normalizes endpoints, and maps provider-specific exceptions
    to typed ModelSentinel exceptions.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_key:
            raise AuthenticationError(
                "OpenAI API key missing. Provide api_key argument or set OPENAI_API_KEY environment variable."
            )
        self._api_key = resolved_key
        self._client: Any = None

    def __repr__(self) -> str:
        """Ensure secret keys are NEVER leaked via string representations."""
        masked = mask_secret(self._api_key)
        return (
            f"OpenAIAdapter(model='{self.model}', base_url='{self.base_url}', "
            f"api_key='{masked}', timeout={self.timeout})"
        )

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as err:
                raise ModelAdapterError(
                    "openai package is required to use OpenAIAdapter. Install with 'pip install modelsentinel[openai]'."
                ) from err
            self._client = OpenAI(
                api_key=self._api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        """Invoke OpenAI chat completion and return normalized text response."""
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                **kwargs,
            )
            choice = response.choices[0]
            return choice.message.content or ""
        except Exception as exc:
            exc_name = exc.__class__.__name__
            msg = str(exc)
            if "Authentication" in exc_name or "InvalidApiKey" in msg or "401" in msg:
                raise AuthenticationError(f"OpenAI authentication failed: {msg}") from exc
            if "RateLimit" in exc_name or "429" in msg:
                raise RateLimitError(f"OpenAI rate limit exceeded: {msg}") from exc
            if "APIConnection" in exc_name or "Timeout" in exc_name or "ConnectError" in msg:
                raise ProviderNetworkError(f"Network error contacting OpenAI: {msg}") from exc
            raise ModelAdapterError(f"OpenAI call failed ({exc_name}): {msg}") from exc

    async def agenerate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        """Asynchronously invoke OpenAI chat completion via thread offload."""
        import asyncio

        return await asyncio.to_thread(
            self.generate,
            messages,
            temperature=temperature,
            **kwargs,
        )


from modelsentinel.schemas import ValidationDiagnostic

_mask_secret = mask_secret
MockGenerator = MockAdapter


@dataclass
class AttemptRecord:
    """Record of an individual generation and validation attempt."""

    attempt_number: int
    prompt: str = ""
    raw_output: str = ""
    success: bool = False
    diagnostics: list[Any] = field(default_factory=list)
    extracted_data: Any = None
    duration_seconds: float = 0.0
    error_type: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_number": self.attempt_number,
            "prompt": self.prompt,
            "raw_output": self.raw_output,
            "success": self.success,
            "diagnostics": [getattr(d, "to_dict", lambda: str(d))() for d in self.diagnostics],
            "extracted_data": self.extracted_data,
            "duration_seconds": round(self.duration_seconds, 4),
            "error_type": self.error_type,
            "error_message": self.error_message,
        }


from typing import Generic, TypeVar
T = TypeVar("T")

@dataclass
class GuardResult(Generic[T]):
    """Structured result returned by ModelSentinel generation."""

    success: bool
    data: T | None = None
    raw_output: str = ""
    attempts: int = 1
    recovered: bool = False
    diagnostics: list[Any] = field(default_factory=list)
    history: list[AttemptRecord] = field(default_factory=list)
    elapsed_time: float = 0.0
    error_type: str | None = None
    error_message: str | None = None
    trace: Any = None
    tool_calls: list[Any] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data_dump = None
        if self.data is not None:
            if hasattr(self.data, "model_dump"):
                data_dump = self.data.model_dump()
            elif hasattr(self.data, "dict"):
                data_dump = self.data.dict()
            else:
                data_dump = str(self.data)

        return {
            "success": self.success,
            "data": data_dump,
            "raw_output": self.raw_output,
            "attempts": self.attempts,
            "recovered": self.recovered,
            "diagnostics": [getattr(d, "to_dict", lambda: str(d))() for d in self.diagnostics],
            "history": [h.to_dict() for h in self.history],
            "elapsed_time": round(self.elapsed_time, 4),
            "error_type": self.error_type,
            "error_message": self.error_message,
        }

    def summary(self) -> str:
        status = "SUCCESS" if self.success else f"FAILED ({self.error_type or 'UNKNOWN'})"
        rec = " [RECOVERED]" if self.recovered else ""
        return (
            f"ModelSentinel Result: {status}{rec} | "
            f"Attempts: {self.attempts} | "
            f"Latency: {self.elapsed_time:.3f}s"
        )
