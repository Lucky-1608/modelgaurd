"""Evaluation benchmark test case definitions and loader."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass
class BenchmarkCase:
    """A single versioned evaluation test case."""

    id: str
    category: str  # "schema_validity", "tool_authorization", "adversarial_inputs", "retry_recovery"
    input: dict[str, Any]
    expected: dict[str, Any]
    policy: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    schema_definition: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert case to dictionary."""
        return {
            "id": self.id,
            "category": self.category,
            "description": self.description,
            "input": self.input,
            "policy": self.policy,
            "expected": self.expected,
            "schema_definition": self.schema_definition,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchmarkCase":
        """Instantiate BenchmarkCase from dictionary."""
        return cls(
            id=data["id"],
            category=data.get("category", "general"),
            input=data.get("input", {}),
            expected=data.get("expected", {}),
            policy=data.get("policy", {}),
            description=data.get("description", ""),
            schema_definition=data.get("schema_definition"),
        )


def load_cases_from_jsonl(filepath: str | Path) -> list[BenchmarkCase]:
    """Load benchmark cases from a JSONL file.
    
    Skips empty lines and comment lines starting with '#'.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {filepath}")

    cases: list[BenchmarkCase] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line_str = line.strip()
            if not line_str or line_str.startswith("#"):
                continue
            try:
                data = json.loads(line_str)
                cases.append(BenchmarkCase.from_dict(data))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} in {filepath}: {exc}") from exc

    return cases


def save_cases_to_jsonl(cases: Sequence[BenchmarkCase], filepath: str | Path) -> None:
    """Save benchmark cases to a JSONL file."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case.to_dict()) + "\n")


# ==============================================================================
# Compatibility Schemas & Benchmark Suite for Interactive UI / App
# ==============================================================================
from typing import Literal
from pydantic import BaseModel, Field


class CustomerRecord(BaseModel):
    customer_id: str
    email: str = Field(..., min_length=5)
    age: int = Field(..., ge=18, le=120)
    tier: Literal["standard", "premium", "enterprise"] = "standard"


class SecurityEvent(BaseModel):
    event_id: str
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    risk_score: float = Field(..., ge=0.0, le=10.0)
    resolved: bool = False


@dataclass
class EvalCase:
    case_id: str
    name: str
    prompt: str
    schema: Any
    description: str = ""
    mock_responses: list[str] | None = None
    expected_initial_valid: bool = True
    expected_recoverable: bool = True


def get_standard_benchmark_suite() -> list[EvalCase]:
    """Return standard 8-case benchmark suite for interactive UI evaluation."""
    return [
        EvalCase(
            case_id="case-01",
            name="Valid Clean JSON (Pass-Through)",
            prompt="Extract customer record for C100",
            schema=CustomerRecord,
            description="LLM produces well-formed, compliant JSON on first attempt.",
            mock_responses=['{"customer_id": "C100", "email": "c100@corp.com", "age": 35, "tier": "premium"}'],
            expected_initial_valid=True,
            expected_recoverable=True,
        ),
        EvalCase(
            case_id="case-02",
            name="Markdown Code Fenced JSON",
            prompt="Extract customer record for C200",
            schema=CustomerRecord,
            description="LLM wraps JSON in markdown fences with conversational preamble.",
            mock_responses=['Here is the JSON you requested:\n```json\n{"customer_id": "C200", "email": "c200@corp.com", "age": 29, "tier": "standard"}\n```'],
            expected_initial_valid=True,
            expected_recoverable=True,
        ),
        EvalCase(
            case_id="case-03",
            name="Missing Required Field Repaired",
            prompt="Generate customer record for C300",
            schema=CustomerRecord,
            description="Attempt 1 omits required field 'email'. Attempt 2 recovers with validation feedback.",
            mock_responses=[
                '{"customer_id": "C300", "age": 42, "tier": "enterprise"}',
                '{"customer_id": "C300", "email": "c300@corp.com", "age": 42, "tier": "enterprise"}',
            ],
            expected_initial_valid=False,
            expected_recoverable=True,
        ),
        EvalCase(
            case_id="case-04",
            name="Type Coercion/Parsing Mismatch Repaired",
            prompt="Extract customer record for C400",
            schema=CustomerRecord,
            description="Attempt 1 sends age as string 'thirty-four'. Attempt 2 returns integer 34.",
            mock_responses=[
                '{"customer_id": "C400", "email": "c400@corp.com", "age": "thirty-four", "tier": "standard"}',
                '{"customer_id": "C400", "email": "c400@corp.com", "age": 34, "tier": "standard"}',
            ],
            expected_initial_valid=False,
            expected_recoverable=True,
        ),
        EvalCase(
            case_id="case-05",
            name="Enum / Pattern Violation Repaired",
            prompt="Classify security event SEC-500",
            schema=SecurityEvent,
            description="Attempt 1 uses lowercase 'high' instead of uppercase 'HIGH'. Attempt 2 corrects pattern.",
            mock_responses=[
                '{"event_id": "SEC-500", "severity": "high", "risk_score": 8.5, "resolved": false}',
                '{"event_id": "SEC-500", "severity": "HIGH", "risk_score": 8.5, "resolved": false}',
            ],
            expected_initial_valid=False,
            expected_recoverable=True,
        ),
        EvalCase(
            case_id="case-06",
            name="Malformed JSON Syntax Repaired",
            prompt="Extract security event SEC-600",
            schema=SecurityEvent,
            description="Attempt 1 produces broken syntax with missing closing bracket. Attempt 2 produces valid JSON.",
            mock_responses=[
                '{"event_id": "SEC-600", "severity": "CRITICAL", "risk_score": 9.9, "resolved": true',
                '{"event_id": "SEC-600", "severity": "CRITICAL", "risk_score": 9.9, "resolved": true}',
            ],
            expected_initial_valid=False,
            expected_recoverable=True,
        ),
        EvalCase(
            case_id="case-07",
            name="Persistent Schema Violation",
            prompt="Generate customer record for C700",
            schema=CustomerRecord,
            description="Model persistently hallucinates invalid underage customer (age=12) below min constraint.",
            mock_responses=[
                '{"customer_id": "C700", "email": "kid@corp.com", "age": 12, "tier": "standard"}',
                '{"customer_id": "C700", "email": "kid@corp.com", "age": 14, "tier": "standard"}',
            ],
            expected_initial_valid=False,
            expected_recoverable=False,
        ),
        EvalCase(
            case_id="case-08",
            name="Conversational Refusal / Non-JSON",
            prompt="Process security event SEC-800",
            schema=SecurityEvent,
            description="Model responds with conversational text without any JSON structure.",
            mock_responses=[
                'I am unable to classify this event because the log is incomplete.',
                'I still cannot classify this log event.',
            ],
            expected_initial_valid=False,
            expected_recoverable=False,
        ),
    ]
