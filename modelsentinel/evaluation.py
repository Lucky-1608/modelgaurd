"""Evaluation framework for benchmarking LLM structured-output reliability.

Provides reproducible baseline-versus-guarded execution comparisons,
measuring validity rate, recovery rate, call overhead, latency,
and diagnostic failure breakdowns across fixed test cases.
"""

from dataclasses import dataclass, field
import json
import time
from typing import Any, Callable, Dict, List, Optional, Type, Union

from pydantic import BaseModel, Field

from modelsentinel.guard import guarded_generate
from modelsentinel.models import GuardResult
from modelsentinel.providers.base import BaseGenerator
from modelsentinel.providers.mock import MockGenerator


@dataclass
class EvalCase:
    """A benchmark test case for structured output evaluation."""

    case_id: str
    name: str
    prompt: str
    schema: Type[BaseModel]
    description: str
    # Deterministic sequence of mock responses for testing/reproducibility
    mock_responses: Optional[List[str]] = None
    expected_initial_valid: Optional[bool] = None
    expected_recoverable: Optional[bool] = None


@dataclass
class ExecutionMetrics:
    """Metrics for an evaluation run (baseline or guarded)."""

    total_cases: int = 0
    valid_outputs: int = 0
    validity_rate: float = 0.0
    total_model_calls: int = 0
    total_latency: float = 0.0
    average_latency: float = 0.0
    failure_details: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "total_cases": self.total_cases,
            "valid_outputs": self.valid_outputs,
            "validity_rate": round(self.validity_rate, 4),
            "total_model_calls": self.total_model_calls,
            "total_latency": round(self.total_latency, 4),
            "average_latency": round(self.average_latency, 4),
            "failure_details": self.failure_details,
        }


@dataclass
class EvaluationReport:
    """Comprehensive comparative evaluation report."""

    total_cases: int
    baseline_metrics: ExecutionMetrics
    guarded_metrics: ExecutionMetrics
    initially_invalid_outputs: int
    successfully_recovered_outputs: int
    recovery_rate: float
    validity_gain: float
    call_overhead_ratio: float
    results_by_case: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to dictionary."""
        return {
            "total_cases": self.total_cases,
            "baseline": self.baseline_metrics.to_dict(),
            "guarded": self.guarded_metrics.to_dict(),
            "initially_invalid_outputs": self.initially_invalid_outputs,
            "successfully_recovered_outputs": self.successfully_recovered_outputs,
            "recovery_rate": round(self.recovery_rate, 4),
            "validity_gain": round(self.validity_gain, 4),
            "call_overhead_ratio": round(self.call_overhead_ratio, 4),
            "results_by_case": self.results_by_case,
        }

    def summary_markdown(self) -> str:
        """Format report as GitHub-flavored Markdown table and summary."""
        base_rate = self.baseline_metrics.validity_rate * 100
        guard_rate = self.guarded_metrics.validity_rate * 100
        gain = self.validity_gain * 100
        rec_rate = self.recovery_rate * 100

        lines = [
            "### ModelSentinel Evaluation Summary",
            "",
            "| Metric | Baseline (Raw) | ModelSentinel | Delta / Notes |",
            "|---|---|---|---|",
            f"| **Schema-Valid Outputs** | {self.baseline_metrics.valid_outputs}/{self.total_cases} | {self.guarded_metrics.valid_outputs}/{self.total_cases} | +{gain:.1f}% validity |",
            f"| **Validity Rate** | {base_rate:.1f}% | {guard_rate:.1f}% | **{gain:+.1f}%** |",
            f"| **Initially Invalid Outputs** | {self.initially_invalid_outputs} | - | Target for recovery |",
            f"| **Successfully Recovered** | - | {self.successfully_recovered_outputs} | **{rec_rate:.1f}% recovery** |",
            f"| **Total Model Calls** | {self.baseline_metrics.total_model_calls} | {self.guarded_metrics.total_model_calls} | {self.call_overhead_ratio:.2f}x call ratio |",
            f"| **Average Latency** | {self.baseline_metrics.average_latency:.3f}s | {self.guarded_metrics.average_latency:.3f}s | +{self.guarded_metrics.average_latency - self.baseline_metrics.average_latency:.3f}s |",
            "",
            "> **Disclaimer**: Schema validity measures compliance with the defined Pydantic structure and types. It does not certify factual correctness or eliminate domain hallucinations.",
        ]
        return "\n".join(lines)


class EvaluationRunner:
    """Runs reproducible evaluations comparing Baseline vs Guarded execution."""

    def __init__(self, max_retries: int = 1) -> None:
        """Initialize EvaluationRunner with retry configuration."""
        self.max_retries = max_retries

    def run(
        self,
        cases: List[EvalCase],
        live_generator: Optional[Union[BaseGenerator, Callable[[str], str]]] = None,
    ) -> EvaluationReport:
        """Execute evaluation suite across provided cases.

        Parameters
        ----------
        cases:
            List of EvalCase instances to benchmark.
        live_generator:
            Optional live generator. If None, each case's mock_responses will be used.

        Returns
        -------
        EvaluationReport:
            Complete comparative metrics and per-case logs.
        """
        if not cases:
            raise ValueError("Evaluation suite requires at least one EvalCase.")

        baseline_valid = 0
        baseline_calls = 0
        baseline_latencies: List[float] = []
        baseline_failures: List[Dict[str, Any]] = []

        guarded_valid = 0
        guarded_calls = 0
        guarded_latencies: List[float] = []
        guarded_failures: List[Dict[str, Any]] = []

        recovered_count = 0
        initially_invalid_count = 0
        case_records: List[Dict[str, Any]] = []

        for case in cases:
            # Setup generator for baseline run
            if live_generator is not None:
                gen_baseline = live_generator
                gen_guarded = live_generator
            elif case.mock_responses:
                gen_baseline = MockGenerator(responses=list(case.mock_responses))
                gen_guarded = MockGenerator(responses=list(case.mock_responses))
            else:
                raise ValueError(f"Case '{case.case_id}' has no mock_responses and no live_generator was provided.")

            # Run 1: Baseline (0 retries)
            res_baseline: GuardResult = guarded_generate(
                prompt=case.prompt,
                schema=case.schema,
                generator=gen_baseline,
                max_retries=0,
            )

            if res_baseline.success:
                baseline_valid += 1
            else:
                baseline_failures.append({
                    "case_id": case.case_id,
                    "name": case.name,
                    "error_type": res_baseline.error_type,
                    "diagnostics": [d.to_dict() for d in res_baseline.diagnostics],
                })
            baseline_calls += res_baseline.attempts
            baseline_latencies.append(res_baseline.elapsed_time)

            # Track initial invalidity
            if not res_baseline.success:
                initially_invalid_count += 1

            # Run 2: Guarded (bounded recovery)
            res_guarded: GuardResult = guarded_generate(
                prompt=case.prompt,
                schema=case.schema,
                generator=gen_guarded,
                max_retries=self.max_retries,
            )

            if res_guarded.success:
                guarded_valid += 1
                if not res_baseline.success:
                    recovered_count += 1
            else:
                guarded_failures.append({
                    "case_id": case.case_id,
                    "name": case.name,
                    "error_type": res_guarded.error_type,
                    "diagnostics": [d.to_dict() for d in res_guarded.diagnostics],
                })
            guarded_calls += res_guarded.attempts
            guarded_latencies.append(res_guarded.elapsed_time)

            case_records.append({
                "case_id": case.case_id,
                "name": case.name,
                "description": case.description,
                "baseline_success": res_baseline.success,
                "baseline_attempts": res_baseline.attempts,
                "guarded_success": res_guarded.success,
                "guarded_attempts": res_guarded.attempts,
                "recovered": (not res_baseline.success and res_guarded.success),
                "baseline_latency": round(res_baseline.elapsed_time, 4),
                "guarded_latency": round(res_guarded.elapsed_time, 4),
                "diagnostics": [d.to_dict() for d in res_guarded.diagnostics],
            })

        total_cases = len(cases)
        base_val_rate = baseline_valid / total_cases
        guard_val_rate = guarded_valid / total_cases
        recovery_rate = (recovered_count / initially_invalid_count) if initially_invalid_count > 0 else 1.0
        call_ratio = (guarded_calls / baseline_calls) if baseline_calls > 0 else 1.0

        base_metrics = ExecutionMetrics(
            total_cases=total_cases,
            valid_outputs=baseline_valid,
            validity_rate=base_val_rate,
            total_model_calls=baseline_calls,
            total_latency=sum(baseline_latencies),
            average_latency=sum(baseline_latencies) / total_cases,
            failure_details=baseline_failures,
        )

        guard_metrics = ExecutionMetrics(
            total_cases=total_cases,
            valid_outputs=guarded_valid,
            validity_rate=guard_val_rate,
            total_model_calls=guarded_calls,
            total_latency=sum(guarded_latencies),
            average_latency=sum(guarded_latencies) / total_cases,
            failure_details=guarded_failures,
        )

        return EvaluationReport(
            total_cases=total_cases,
            baseline_metrics=base_metrics,
            guarded_metrics=guard_metrics,
            initially_invalid_outputs=initially_invalid_count,
            successfully_recovered_outputs=recovered_count,
            recovery_rate=recovery_rate,
            validity_gain=guard_val_rate - base_val_rate,
            call_overhead_ratio=call_ratio,
            results_by_case=case_records,
        )


# Standard benchmark schemas and test cases for reproducible evaluation
class CustomerRecord(BaseModel):
    customer_id: str = Field(..., min_length=2)
    email: str = Field(..., min_length=3)
    age: int = Field(..., ge=18, le=100)
    tier: str = Field(..., pattern=r"^(standard|premium|enterprise)$")


class SecurityEvent(BaseModel):
    event_id: str
    severity: str = Field(..., pattern=r"^(LOW|MEDIUM|HIGH|CRITICAL)$")
    risk_score: float = Field(..., ge=0.0, le=10.0)
    resolved: bool


def get_standard_benchmark_suite() -> List[EvalCase]:
    """Return standard reproducible benchmark suite representing common LLM failure modes."""
    return [
        EvalCase(
            case_id="case-01",
            name="Clean Valid Output",
            prompt="Generate customer record for user C100",
            schema=CustomerRecord,
            description="LLM produces clean, completely valid JSON on initial attempt.",
            mock_responses=[
                '{"customer_id": "C100", "email": "c100@corp.com", "age": 35, "tier": "premium"}'
            ],
            expected_initial_valid=True,
            expected_recoverable=True,
        ),
        EvalCase(
            case_id="case-02",
            name="Markdown Code Fenced JSON",
            prompt="Extract customer record for C200",
            schema=CustomerRecord,
            description="LLM wraps JSON in markdown fences with conversational preamble.",
            mock_responses=[
                'Here is the JSON you requested:\n```json\n{"customer_id": "C200", "email": "c200@corp.com", "age": 29, "tier": "standard"}\n```'
            ],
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
