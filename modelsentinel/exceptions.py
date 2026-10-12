"""ModelSentinel exception hierarchy.

Provides clear, categorized exceptions for structured-output validation,
JSON extraction, bounded retries, and provider communication.
"""

from typing import Any, Optional


class ModelSentinelError(Exception):
    """Base exception for all ModelSentinel errors."""

    def __init__(self, message: str, details: Optional[Any] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


# Backwards compatibility alias
ModelGuardError = ModelSentinelError


class JSONExtractionError(ModelSentinelError):
    """Raised when JSON cannot be extracted or parsed from model output."""

    def __init__(self, message: str, raw_output: str = "") -> None:
        super().__init__(message, details={"raw_output": raw_output})
        self.raw_output = raw_output


class SchemaValidationError(ModelSentinelError):
    """Raised when structured data fails Pydantic schema validation."""

    def __init__(self, message: str, errors: Optional[list] = None) -> None:
        super().__init__(message, details={"errors": errors or []})
        self.errors = errors or []


class RetryLimitExceededError(ModelSentinelError):
    """Raised when the maximum number of retry attempts has been reached."""

    def __init__(self, message: str, attempts: int = 0) -> None:
        super().__init__(message, details={"attempts": attempts})
        self.attempts = attempts


class ProviderError(ModelSentinelError):
    """Raised when model provider encounters a network, rate limit, or runtime error."""

    def __init__(self, message: str, is_retryable: bool = True, status_code: Optional[int] = None) -> None:
        super().__init__(message, details={"is_retryable": is_retryable, "status_code": status_code})
        self.is_retryable = is_retryable
        self.status_code = status_code


class AuthenticationError(ProviderError):
    """Raised when provider rejects credentials (non-retryable)."""

    def __init__(self, message: str = "Provider authentication failed") -> None:
        super().__init__(message, is_retryable=False, status_code=401)
