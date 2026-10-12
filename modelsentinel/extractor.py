"""JSON extraction and sanitization utility for LLM raw outputs.

Robustly extracts JSON structures (objects or arrays) from raw text,
handling markdown code blocks, conversational preambles/postambles,
and dirty whitespace without silently inventing or modifying field data.
"""

import json
import re
from typing import Any, Optional, Tuple, Union

from modelsentinel.exceptions import JSONExtractionError

# Regular expression to match markdown code blocks
CODE_BLOCK_PATTERN = re.compile(
    r"```(?:json)?\s*([\s\S]*?)\s*```",
    re.IGNORECASE,
)


def _try_parse(text: str) -> Optional[Union[dict, list]]:
    """Attempt direct json.loads on stripped text.

    Returns the parsed dict/list if successful, None otherwise.
    """
    clean = text.strip()
    if not clean:
        return None
    try:
        parsed = json.loads(clean)
        if isinstance(parsed, (dict, list)):
            return parsed
        return None
    except (json.JSONDecodeError, ValueError):
        return None


def _find_balanced_json(text: str) -> Optional[Union[dict, list]]:
    """Find outermost balanced JSON object {...} or array [...].

    Scans the text for candidate start tokens '{' or '[', matching with
    balanced closing tokens while respecting string quotes and escapes.
    """
    candidates = []

    # Find candidate start positions
    for i, char in enumerate(text):
        if char in ("{", "["):
            closing_char = "}" if char == "{" else "]"
            depth = 0
            in_string = False
            escape = False

            for j in range(i, len(text)):
                c = text[j]
                if in_string:
                    if escape:
                        escape = False
                    elif c == "\\":
                        escape = True
                    elif c == '"':
                        in_string = False
                else:
                    if c == '"':
                        in_string = True
                    elif c == char:
                        depth += 1
                    elif c == closing_char:
                        depth -= 1
                        if depth == 0:
                            candidate = text[i : j + 1]
                            parsed = _try_parse(candidate)
                            if parsed is not None:
                                return parsed
                            break
    return None


def extract_json(raw_text: Optional[str]) -> Tuple[Optional[Union[dict, list]], Optional[str]]:
    """Extract and parse JSON from raw model output.

    Parameters
    ----------
    raw_text:
        Raw string output from a language model call.

    Returns
    -------
    Tuple[Optional[Union[dict, list]], Optional[str]]:
        (parsed_json, None) if successful, or (None, error_description) if failed.
    """
    if raw_text is None or not raw_text.strip():
        return None, "Empty response received: output contains no text or JSON."

    cleaned = raw_text.strip()

    # Step 1: Direct JSON parsing
    direct = _try_parse(cleaned)
    if direct is not None:
        return direct, None

    # Step 2: Extract from markdown code fences (```json ... ``` or ``` ... ```)
    matches = CODE_BLOCK_PATTERN.findall(cleaned)
    for block_content in matches:
        parsed = _try_parse(block_content)
        if parsed is not None:
            return parsed, None
        # Try balanced search within the fence block as well
        balanced = _find_balanced_json(block_content)
        if balanced is not None:
            return balanced, None

    # Step 3: Find outermost balanced bracket/brace block in the full text
    balanced = _find_balanced_json(cleaned)
    if balanced is not None:
        return balanced, None

    # Step 4: Diagnosis of common failures to report helpful error message
    if "{" not in cleaned and "[" not in cleaned:
        return None, "No JSON object or array delimiters found in output."

    try:
        json.loads(cleaned)
    except json.JSONDecodeError as err:
        return None, f"Malformed JSON: {err.msg} at line {err.lineno}, column {err.colno}."

    return None, "Unable to extract valid JSON structure from model output."


def extract_json_or_raise(raw_text: Optional[str]) -> Union[dict, list]:
    """Extract and parse JSON from raw model output, raising JSONExtractionError on failure."""
    data, err = extract_json(raw_text)
    if data is None:
        raise JSONExtractionError(err or "Failed to extract JSON", raw_output=raw_text or "")
    return data
