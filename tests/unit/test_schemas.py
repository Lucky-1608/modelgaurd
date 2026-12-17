"""Unit tests for schema extraction, validation, and diagnostics."""

import pytest
from pydantic import BaseModel, Field
from modelsentinel.errors import OutputExtractionError, SchemaValidationError
from modelsentinel.schemas import (
    extract_json,
    extract_json_or_raise,
    format_schema_instruction,
    validate_schema,
    validate_schema_or_raise,
)


class UserSchema(BaseModel):
    name: str
    age: int = Field(..., ge=0)
    email: str


def test_extract_clean_json_object() -> None:
    data, err = extract_json('{"name": "Alice", "age": 30}')
    assert err is None
    assert data == {"name": "Alice", "age": 30}


def test_extract_markdown_fenced_json() -> None:
    raw = "```json\n{\"name\": \"Bob\", \"age\": 25}\n```"
    data, err = extract_json(raw)
    assert err is None
    assert data == {"name": "Bob", "age": 25}


def test_extract_conversational_wrapping() -> None:
    raw = "Here is the response:\n{\"name\": \"Charlie\", \"age\": 40}\nHope this helps!"
    data, err = extract_json(raw)
    assert err is None
    assert data == {"name": "Charlie", "age": 40}


def test_extract_empty_or_whitespace() -> None:
    data, err = extract_json("   \n\t  ")
    assert data is None
    assert err is not None
    assert "Empty or whitespace" in err


def test_extract_malformed_syntax() -> None:
    data, err = extract_json("Not a json at all")
    assert data is None
    assert err is not None
    assert "Could not extract" in err


def test_extract_json_or_raise() -> None:
    with pytest.raises(OutputExtractionError):
        extract_json_or_raise("Invalid")

    assert extract_json_or_raise('{"k": 1}') == {"k": 1}


def test_validate_schema_success() -> None:
    obj, diags = validate_schema({"name": "David", "age": 33, "email": "d@x.com"}, UserSchema)
    assert diags == []
    assert isinstance(obj, UserSchema)
    assert obj.name == "David"
    assert obj.age == 33


def test_validate_schema_missing_and_wrong_type() -> None:
    # missing email, wrong type for age
    obj, diags = validate_schema({"name": "Eve", "age": "thirty"}, UserSchema)
    assert obj is None
    assert len(diags) >= 1
    paths = [d.path for d in diags]
    assert "email" in paths or "age" in paths


def test_validate_schema_or_raise() -> None:
    with pytest.raises(SchemaValidationError):
        validate_schema_or_raise({"name": "Frank"}, UserSchema)


def test_format_schema_instruction() -> None:
    inst = format_schema_instruction(UserSchema)
    assert "UserSchema" not in inst or "properties" in inst
    assert "name" in inst
    assert "email" in inst
