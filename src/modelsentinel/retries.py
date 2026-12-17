"""Bounded retry management and diagnostic repair prompt generation."""

from dataclasses import dataclass, field
from typing import Sequence, Type
from pydantic import BaseModel

from modelsentinel.errors import (
    AuthenticationError,
    ModelSentinelError,
    PolicyViolationError,
    RetryExhaustedError,
)
from modelsentinel.schemas import ValidationDiagnostic


@dataclass
class RetryConfig:
    """Configuration governing retry limits and error handling."""

    max_retries: int = 1
    backoff_seconds: float = 0.0
    non_retryable_errors: tuple[Type[Exception], ...] = (
        AuthenticationError,
        PolicyViolationError,
    )

    def is_retryable(self, exception: Exception) -> bool:
        """Determine if an exception should trigger a retry."""
        return not isinstance(exception, self.non_retryable_errors)


def construct_repair_prompt(
    original_prompt: str,
    raw_output: str,
    diagnostics: Sequence[ValidationDiagnostic] | str,
    schema: Type[BaseModel] | None = None,
) -> str:
    """Construct a precise, non-hallucinated repair feedback prompt.
    
    Instructs the model on the exact validation or parsing errors encountered
    and directs it to output only the corrected JSON.
    """
    if isinstance(diagnostics, str):
        diag_lines = f"- {diagnostics}"
    else:
        diag_lines = "\n".join(d.format_line() for d in diagnostics)

    schema_ref = ""
    if schema is not None:
        schema_ref = f"\nTarget schema: {schema.__name__}"

    return (
        f"Your previous response failed validation with the following errors:\n"
        f"{diag_lines}{schema_ref}\n\n"
        f"Previous invalid output:\n"
        f"```\n{raw_output[:800]}\n```\n\n"
        f"Please provide the corrected output strictly addressing the errors above.\n"
        f"Return ONLY valid JSON matching the required schema without explanation."
    )
