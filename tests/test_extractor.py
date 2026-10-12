"""Unit tests for JSON extraction and sanitization utility."""

import pytest
from modelsentinel.exceptions import JSONExtractionError
from modelsentinel.extractor import extract_json, extract_json_or_raise


def test_extract_clean_json_object():
    raw = '{"name": "Alice", "age": 30}'
    data, err = extract_json(raw)
    assert err is None
    assert data == {"name": "Alice", "age": 30}


def test_extract_clean_json_array():
    raw = '[{"id": 1}, {"id": 2}]'
    data, err = extract_json(raw)
    assert err is None
    assert data == [{"id": 1}, {"id": 2}]


def test_extract_markdown_fenced_json():
    raw = """Here is the result:
```json
{
  "name": "Bob",
  "age": 25
}
```
Hope that helps!"""
    data, err = extract_json(raw)
    assert err is None
    assert data == {"name": "Bob", "age": 25}


def test_extract_markdown_fenced_without_language_tag():
    raw = """```
{"name": "Carol", "age": 42}
```"""
    data, err = extract_json(raw)
    assert err is None
    assert data == {"name": "Carol", "age": 42}


def test_extract_conversational_preamble_and_postamble():
    raw = """Certainly! Based on your request, here is the generated output:
{"name": "David", "age": 19, "active": true}
Please let me know if you need changes."""
    data, err = extract_json(raw)
    assert err is None
    assert data == {"name": "David", "age": 19, "active": True}


def test_extract_empty_or_whitespace_response():
    data, err = extract_json("")
    assert data is None
    assert "Empty response" in err

    data, err = extract_json("   \n\t  ")
    assert data is None
    assert "Empty response" in err

    data, err = extract_json(None)
    assert data is None
    assert "Empty response" in err


def test_extract_malformed_json_syntax():
    raw = '{"name": "Eve", "age": 28, broken}'
    data, err = extract_json(raw)
    assert data is None
    assert "Malformed JSON" in err or "delimiters" in err


def test_extract_no_json_delimiters():
    raw = "I am sorry, but as an AI I cannot fulfill this request."
    data, err = extract_json(raw)
    assert data is None
    assert "No JSON object or array delimiters found" in err


def test_extract_json_or_raise_success_and_failure():
    data = extract_json_or_raise('{"ok": true}')
    assert data == {"ok": True}

    with pytest.raises(JSONExtractionError) as exc_info:
        extract_json_or_raise("Invalid plain text")
    assert "No JSON" in exc_info.value.message or "Unable" in exc_info.value.message
    assert exc_info.value.raw_output == "Invalid plain text"
