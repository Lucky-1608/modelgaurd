"""Core ModelSentinel execution harness.

Provides guarded generation wrapping language model calls with structured-output
validation, bounded recovery using diagnostic feedback, and comprehensive telemetry.
"""

import inspect
import json
import time
from typing import Any, Callable, List, Optional, Type, TypeVar, Union

from pydantic import BaseModel, ValidationError

from modelsentinel.exceptions import (
    AuthenticationError,
    JSONExtractionError,
    ModelSentinelError,
    ProviderError,
)
from modelsentinel.extractor import extract_json
from modelsentinel.models import AttemptRecord, GuardResult, ValidationDiagnostic
from modelsentinel.providers.base import BaseGenerator

T = TypeVar("T", bound=BaseModel)

# Hard boundary for safety against accidental infinite loops or excessive cost
MAX_ALLOWED_RETRIES = 5
DEFAULT_MAX_RETRIES = 1


def _extract_diagnostics_from_validation_error(error: ValidationError) -> List[ValidationDiagnostic]:
    """Convert Pydantic ValidationError into structured ValidationDiagnostics."""
    diagnostics: List[ValidationDiagnostic] = []
    for err in error.errors():
        loc_parts = [str(p) for p in err.get("loc", ())]
        path = ".".join(loc_parts)
        diagnostics.append(
            ValidationDiagnostic(
                path=path,
                message=err.get("msg", "Validation error"),
                error_type=err.get("type", "value_error"),
                input_value=err.get("input"),
            )
        )
    return diagnostics


def default_feedback_formatter(
    original_prompt: str,
    previous_raw: str,
    diagnostics: List[ValidationDiagnostic],
    schema: Type[BaseModel],
) -> str:
    """Format structured feedback prompt for repair attempt."""
    diagnostics_text = "\n".join(d.format_line() for d in diagnostics)
    schema_json = json.dumps(schema.model_json_schema(), indent=2)

    return (
        f"{original_prompt}\n\n"
        f"--- VALIDATION FEEDBACK ---\n"
        f"Your previous output failed structured validation with the following errors:\n"
        f"{diagnostics_text}\n\n"
        f"Required JSON Schema:\n"
        f"{schema_json}\n\n"
        f"Previous output was:\n"
        f"{previous_raw}\n\n"
        f"Instructions:\n"
        f"1. Fix the validation errors listed above.\n"
        f"2. Output ONLY the valid, corrected JSON adhering strictly to the schema.\n"
        f"3. Do not include introductory text, conversational remarks, or explanations."
    )


def guarded_generate(
    prompt: str,
    schema: Type[T],
    generator: Union[BaseGenerator, Callable[[str], str]],
    max_retries: int = DEFAULT_MAX_RETRIES,
    feedback_formatter: Optional[Callable[[str, str, List[ValidationDiagnostic], Type[BaseModel]], str]] = None,
    generator_kwargs: Optional[dict] = None,
) -> GuardResult[T]:
    """Execute model generation with structured validation and bounded recovery.

    Parameters
    ----------
    prompt:
        The initial prompt text to send to the generator.
    schema:
        Pydantic BaseModel class defining the required output structure.
    generator:
        Model generator instance implementing BaseGenerator or a callable (prompt) -> str.
    max_retries:
        Maximum number of repair attempts (default 1, meaning at most 2 total calls).
        Enforced safe maximum is 5.
    feedback_formatter:
        Optional custom function to construct the repair prompt from validation diagnostics.
    generator_kwargs:
        Optional keyword arguments passed directly to the generator.

    Returns
    -------
    GuardResult[T]:
        Structured outcome containing success status, validated data, raw output,
        attempt count, diagnostics, execution history, and latency.
    """
    if not inspect.isclass(schema) or not issubclass(schema, BaseModel):
        raise TypeError(f"schema must be a subclass of pydantic.BaseModel, got {schema}")

    if max_retries < 0:
        raise ValueError(f"max_retries cannot be negative, got {max_retries}")

    if max_retries > MAX_ALLOWED_RETRIES:
        raise ValueError(
            f"max_retries exceeds the safe limit of {MAX_ALLOWED_RETRIES} (received {max_retries})."
        )

    formatter = feedback_formatter or default_feedback_formatter
    kwargs = generator_kwargs or {}

    history: List[AttemptRecord] = []
    current_prompt = prompt
    start_total_time = time.perf_counter()

    # max_retries=1 means at most 2 model calls (attempt 1, attempt 2)
    max_total_attempts = max_retries + 1
    attempt_num = 0

    while attempt_num < max_total_attempts:
        attempt_num += 1
        attempt_start = time.perf_counter()
        raw_output = ""

        # Step 1: Call generator
        try:
            if callable(generator) and not isinstance(generator, BaseGenerator):
                raw_output = generator(current_prompt)
            elif hasattr(generator, "generate"):
                raw_output = generator.generate(current_prompt, **kwargs)
            elif callable(generator):
                raw_output = generator(current_prompt)
            else:
                raise TypeError(f"Generator {type(generator)} must implement BaseGenerator or be callable.")
        except AuthenticationError as auth_err:
            # Authentication errors are non-retryable credentials failures
            attempt_duration = time.perf_counter() - attempt_start
            total_duration = time.perf_counter() - start_total_time
            record = AttemptRecord(
                attempt_number=attempt_num,
                prompt=current_prompt,
                raw_output="",
                success=False,
                duration_seconds=attempt_duration,
                error_type="AUTHENTICATION_ERROR",
                error_message=str(auth_err),
            )
            history.append(record)
            return GuardResult(
                success=False,
                data=None,
                raw_output="",
                attempts=attempt_num,
                diagnostics=[
                    ValidationDiagnostic(
                        path="",
                        message=str(auth_err),
                        error_type="authentication_error",
                    )
                ],
                history=history,
                elapsed_time=total_duration,
                error_type="AUTHENTICATION_ERROR",
                error_message=str(auth_err),
                recovered=False,
            )
        except Exception as gen_err:
            attempt_duration = time.perf_counter() - attempt_start
            total_duration = time.perf_counter() - start_total_time
            is_retryable = getattr(gen_err, "is_retryable", True)

            diag = ValidationDiagnostic(
                path="",
                message=f"Generator invocation failed: {str(gen_err)}",
                error_type="provider_error",
            )
            record = AttemptRecord(
                attempt_number=attempt_num,
                prompt=current_prompt,
                raw_output="",
                success=False,
                diagnostics=[diag],
                duration_seconds=attempt_duration,
                error_type="PROVIDER_ERROR",
                error_message=str(gen_err),
            )
            history.append(record)

            # If error is non-retryable (e.g. 400 Bad Request, 405 Method Not Allowed)
            # or retry budget is exhausted, fail immediately rather than uselessly spinning retries
            if not is_retryable or attempt_num >= max_total_attempts:
                return GuardResult(
                    success=False,
                    data=None,
                    raw_output="",
                    attempts=attempt_num,
                    diagnostics=[diag],
                    history=history,
                    elapsed_time=total_duration,
                    error_type="PROVIDER_ERROR",
                    error_message=str(gen_err),
                    recovered=False,
                )
            # Otherwise retry with same prompt for transient provider error
            continue

        attempt_duration = time.perf_counter() - attempt_start

        # Step 2: Extract JSON from raw output
        extracted_data, extract_err = extract_json(raw_output)

        if extracted_data is None:
            # Extraction failure (e.g. malformed JSON, empty response, or plain text)
            diag = ValidationDiagnostic(
                path="",
                message=extract_err or "JSON extraction failed",
                error_type="json_extraction_error",
                input_value=raw_output[:200] if raw_output else "",
            )
            record = AttemptRecord(
                attempt_number=attempt_num,
                prompt=current_prompt,
                raw_output=raw_output,
                success=False,
                diagnostics=[diag],
                extracted_data=None,
                duration_seconds=attempt_duration,
                error_type="MALFORMED_JSON",
                error_message=extract_err,
            )
            history.append(record)

            if attempt_num < max_total_attempts:
                # Prepare feedback for next attempt
                current_prompt = formatter(prompt, raw_output, [diag], schema)
                continue
            else:
                total_duration = time.perf_counter() - start_total_time
                return GuardResult(
                    success=False,
                    data=None,
                    raw_output=raw_output,
                    attempts=attempt_num,
                    diagnostics=[diag],
                    history=history,
                    elapsed_time=total_duration,
                    error_type="MALFORMED_JSON",
                    error_message=extract_err,
                    recovered=False,
                )

        # Step 3: Validate against Pydantic schema
        try:
            validated_instance = schema.model_validate(extracted_data)
            total_duration = time.perf_counter() - start_total_time
            is_recovered = attempt_num > 1

            record = AttemptRecord(
                attempt_number=attempt_num,
                prompt=current_prompt,
                raw_output=raw_output,
                success=True,
                diagnostics=[],
                extracted_data=extracted_data,
                duration_seconds=attempt_duration,
            )
            history.append(record)

            return GuardResult(
                success=True,
                data=validated_instance,
                raw_output=raw_output,
                attempts=attempt_num,
                diagnostics=[],
                history=history,
                elapsed_time=total_duration,
                recovered=is_recovered,
            )
        except ValidationError as val_err:
            diagnostics = _extract_diagnostics_from_validation_error(val_err)
            record = AttemptRecord(
                attempt_number=attempt_num,
                prompt=current_prompt,
                raw_output=raw_output,
                success=False,
                diagnostics=diagnostics,
                extracted_data=extracted_data,
                duration_seconds=attempt_duration,
                error_type="VALIDATION_FAILED",
                error_message=f"{len(diagnostics)} schema validation errors encountered",
            )
            history.append(record)

            if attempt_num < max_total_attempts:
                current_prompt = formatter(prompt, raw_output, diagnostics, schema)
                continue
            else:
                total_duration = time.perf_counter() - start_total_time
                return GuardResult(
                    success=False,
                    data=None,
                    raw_output=raw_output,
                    attempts=attempt_num,
                    diagnostics=diagnostics,
                    history=history,
                    elapsed_time=total_duration,
                    error_type="VALIDATION_FAILED",
                    error_message="Schema validation failed after exhausting retry budget.",
                    recovered=False,
                )

    # Fallback in case loop exits without return
    total_duration = time.perf_counter() - start_total_time
    return GuardResult(
        success=False,
        data=None,
        raw_output=raw_output,
        attempts=attempt_num,
        diagnostics=history[-1].diagnostics if history else [],
        history=history,
        elapsed_time=total_duration,
        error_type="RETRY_EXHAUSTED",
        error_message="Retry budget exhausted.",
        recovered=False,
    )
