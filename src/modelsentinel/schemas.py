"""Output extraction, Pydantic schema validation, and diagnostic reporting."""

import json
import re
from dataclasses import dataclass
from typing import Any, Type, TypeVar
from pydantic import BaseModel, ValidationError

from modelsentinel.errors import OutputExtractionError, SchemaValidationError

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class ValidationDiagnostic:
    """Structured diagnostic representation of a validation failure."""

    path: str
    message: str
    error_type: str
    input_value: Any = None

    def to_dict(self) -> dict[str, Any]:
        """Convert diagnostic to dictionary representation."""
        return {
            "path": self.path,
            "message": self.message,
            "error_type": self.error_type,
            "input_value": str(self.input_value) if self.input_value is not None else None,
        }

    def format_line(self) -> str:
        """Format as a clear, non-hallucinated diagnostic feedback line."""
        loc = f"Field '{self.path}'" if self.path else "Root schema"
        val = f" (received: {repr(self.input_value)})" if self.input_value is not None else ""
        return f"- {loc}: {self.message}{val} [type: {self.error_type}]"


def extract_json(raw_text: str) -> tuple[Any | None, str | None]:
    """Extract and parse JSON from raw model output.
    
    Handles:
    - Pure JSON strings
    - Markdown fenced code blocks (```json ... ``` or ``` ... ```)
    - Conversational preambles and postambles
    - Leading/trailing whitespace
    
    Returns:
        (parsed_json, error_message)
    """
    if not raw_text or not raw_text.strip():
        return None, "Empty or whitespace-only response from model."

    text = raw_text.strip()

    # 1. Attempt direct parse
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        pass

    # 2. Extract from markdown code fence
    fence_pattern = r"```(?:json)?\s*([\s\S]*?)\s*```"
    matches = re.findall(fence_pattern, text, re.IGNORECASE)
    for candidate in matches:
        candidate_clean = candidate.strip()
        if candidate_clean:
            try:
                return json.loads(candidate_clean), None
            except json.JSONDecodeError:
                continue

    # 3. Locate outer JSON delimiters ({...} or [...])
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidate = text[first_brace : last_brace + 1]
        try:
            return json.loads(candidate), None
        except json.JSONDecodeError:
            pass

    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket != -1 and last_bracket > first_bracket:
        candidate = text[first_bracket : last_bracket + 1]
        try:
            return json.loads(candidate), None
        except json.JSONDecodeError:
            pass

    return None, f"Could not extract valid JSON structure from response: {text[:150]}..."


def extract_json_or_raise(raw_text: str) -> Any:
    """Extract JSON from raw text or raise OutputExtractionError."""
    parsed, err = extract_json(raw_text)
    if err is not None:
        raise OutputExtractionError(err, details={"raw_text": raw_text})
    return parsed


def validate_schema(
    data: Any,
    schema: Type[T],
) -> tuple[T | None, list[ValidationDiagnostic]]:
    """Validate extracted JSON against a Pydantic model.
    
    Never invents missing facts or silently coerces incompatible structures.
    Returns:
        (validated_instance, list_of_diagnostics)
    """
    if isinstance(data, schema):
        return data, []

    if not isinstance(data, dict):
        diag = ValidationDiagnostic(
            path="",
            message=f"Expected JSON object for {schema.__name__}, got {type(data).__name__}",
            error_type="type_error",
            input_value=data,
        )
        return None, [diag]

    try:
        instance = schema.model_validate(data)
        return instance, []
    except ValidationError as exc:
        diagnostics: list[ValidationDiagnostic] = []
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", []))
            diag = ValidationDiagnostic(
                path=loc,
                message=err.get("msg", "Validation error"),
                error_type=err.get("type", "value_error"),
                input_value=err.get("input"),
            )
            diagnostics.append(diag)
        return None, diagnostics


def validate_schema_or_raise(data: Any, schema: Type[T]) -> T:
    """Validate data against schema or raise SchemaValidationError."""
    instance, diags = validate_schema(data, schema)
    if diags:
        formatted = "\n".join(d.format_line() for d in diags)
        raise SchemaValidationError(
            f"Schema validation failed for {schema.__name__}:\n{formatted}",
            details={"diagnostics": [d.to_dict() for d in diags]},
        )
    assert instance is not None
    return instance


def format_schema_instruction(schema: Type[BaseModel]) -> str:
    """Format clear schema instructions and JSON schema for injection into prompts."""
    json_schema = schema.model_json_schema()
    # Strip unnecessary metadata noise for compact prompts
    json_schema.pop("title", None)
    return (
        f"You must return ONLY a valid JSON object strictly matching this schema:\n"
        f"```json\n{json.dumps(json_schema, indent=2)}\n```\n"
        f"Do not include conversational preamble or explanation. Output only raw JSON."
    )
