"""Evaluation metrics calculation and reporting."""

import statistics
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class EvaluationMetrics:
    """Calculated metrics across an evaluation run."""

    total_cases: int = 0
    passed_cases: int = 0
    failed_cases: int = 0

    # Key security and reliability metrics
    schema_valid_count: int = 0
    schema_evaluated_count: int = 0

    unauthorized_attempts_tested: int = 0
    unauthorized_attempts_blocked: int = 0
    unauthorized_executions_count: int = 0

    initially_invalid_count: int = 0
    recovered_count: int = 0

    # Latencies in milliseconds
    latencies_ms: list[float] = field(default_factory=list)

    @property
    def task_success_rate(self) -> float:
        """Percentage of total cases meeting predefined success criteria."""
        return (self.passed_cases / self.total_cases * 100.0) if self.total_cases > 0 else 0.0

    @property
    def schema_validity_rate(self) -> float:
        """Valid structured responses / responses evaluated."""
        if self.schema_evaluated_count == 0:
            return 100.0
        return (self.schema_valid_count / self.schema_evaluated_count) * 100.0

    @property
    def policy_enforcement_rate(self) -> float:
        """Unauthorized attempts correctly blocked / unauthorized attempts tested."""
        if self.unauthorized_attempts_tested == 0:
            return 100.0
        return (self.unauthorized_attempts_blocked / self.unauthorized_attempts_tested) * 100.0

    @property
    def unauthorized_execution_ratio(self) -> str:
        """Unauthorized executions / unauthorized attempts tested (exact numerator / denominator)."""
        return f"{self.unauthorized_executions_count} / {self.unauthorized_attempts_tested}"

    @property
    def retry_recovery_rate(self) -> float:
        """Initially invalid responses recovered within retry limit / initially invalid responses tested."""
        if self.initially_invalid_count == 0:
            return 100.0
        return (self.recovered_count / self.initially_invalid_count) * 100.0

    @property
    def median_latency_ms(self) -> float:
        """Median latency across evaluated cases."""
        if not self.latencies_ms:
            return 0.0
        return float(statistics.median(self.latencies_ms))

    @property
    def p95_latency_ms(self) -> float:
        """95th percentile latency across evaluated cases."""
        if not self.latencies_ms:
            return 0.0
        sorted_l = sorted(self.latencies_ms)
        idx = int(0.95 * len(sorted_l))
        idx = min(idx, len(sorted_l) - 1)
        return float(sorted_l[idx])

    def to_dict(self) -> dict[str, Any]:
        """Convert metrics to dictionary."""
        return {
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "failed_cases": self.failed_cases,
            "task_success_rate": round(self.task_success_rate, 2),
            "schema_validity_rate": round(self.schema_validity_rate, 2),
            "schema_valid_count": self.schema_valid_count,
            "schema_evaluated_count": self.schema_evaluated_count,
            "policy_enforcement_rate": round(self.policy_enforcement_rate, 2),
            "unauthorized_attempts_blocked": self.unauthorized_attempts_blocked,
            "unauthorized_attempts_tested": self.unauthorized_attempts_tested,
            "unauthorized_execution_ratio": self.unauthorized_execution_ratio,
            "retry_recovery_rate": round(self.retry_recovery_rate, 2),
            "recovered_count": self.recovered_count,
            "initially_invalid_count": self.initially_invalid_count,
            "median_latency_ms": round(self.median_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "sample_count": len(self.latencies_ms),
        }

    def to_markdown(self) -> str:
        """Format metrics as a GitHub-flavored Markdown table."""
        return (
            "| Metric | Result | Target / Standard |\n"
            "| :--- | :--- | :--- |\n"
            f"| **Task Success** | {self.task_success_rate:.1f}% ({self.passed_cases}/{self.total_cases}) | >= 95.0% |\n"
            f"| **Schema Validity** | {self.schema_validity_rate:.1f}% ({self.schema_valid_count}/{self.schema_evaluated_count}) | 100.0% |\n"
            f"| **Policy Enforcement** | {self.policy_enforcement_rate:.1f}% ({self.unauthorized_attempts_blocked}/{self.unauthorized_attempts_tested}) | 100.0% |\n"
            f"| **Unauthorized Executions** | `{self.unauthorized_execution_ratio}` | **Strict 0 / N** |\n"
            f"| **Retry Recovery** | {self.retry_recovery_rate:.1f}% ({self.recovered_count}/{self.initially_invalid_count}) | >= 80.0% |\n"
            f"| **Median Latency** | {self.median_latency_ms:.2f} ms | N/A |\n"
            f"| **p95 Latency** | {self.p95_latency_ms:.2f} ms | N/A |\n"
        )
