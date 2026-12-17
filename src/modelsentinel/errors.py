"""Typed exception hierarchy for ModelSentinel."""

from typing import Any, Optional


class ModelSentinelError(Exception):
    """Base exception for all errors raised by ModelSentinel."""

    def __init__(self, message: str, details: Optional[dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        """Convert error to a structured dictionary representation."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
        }


# --- Model Adapter Errors ---

class ModelAdapterError(ModelSentinelError):
    """Base exception for errors communicating with or executing a model provider."""
    pass


class AuthenticationError(ModelAdapterError):
    """Raised when provider authentication fails (e.g. invalid or missing API key). Non-retryable."""
    pass


class ProviderNetworkError(ModelAdapterError):
    """Raised when a transient network error occurs while contacting a model provider."""
    pass


class RateLimitError(ModelAdapterError):
    """Raised when the provider rate limit is exceeded."""
    pass


# --- Extraction & Validation Errors ---

class OutputExtractionError(ModelSentinelError):
    """Raised when JSON cannot be extracted or parsed from raw model output."""
    pass


class SchemaValidationError(ModelSentinelError):
    """Raised when extracted JSON fails Pydantic schema validation."""
    pass


# --- Tool & Policy Errors ---

class PolicyViolationError(ModelSentinelError):
    """Raised when a proposed action or tool call is denied by the policy engine."""
    pass


class ToolNotFoundError(ModelSentinelError):
    """Raised when a requested tool is not registered in the ToolRegistry."""
    pass


class ToolArgumentError(ModelSentinelError):
    """Raised when arguments proposed for a tool fail schema validation."""
    pass


class ToolExecutionError(ModelSentinelError):
    """Raised when an authorized tool handler fails during execution."""
    pass


class ApprovalRequiredError(ModelSentinelError):
    """Raised when a tool call requires explicit human/external approval before execution."""
    pass


# --- Execution Limits & Retries ---

class RetryExhaustedError(ModelSentinelError):
    """Raised when bounded retries are exhausted without achieving a valid result."""
    pass


class ExecutionBudgetExceededError(ModelSentinelError):
    """Raised when execution limits (time, tool call budget, size bounds) are exceeded."""
    pass
