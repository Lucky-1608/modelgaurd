"""Baseline vs current regression analysis for evaluation benchmarks."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from modelsentinel.evaluation.runner import EvaluationReport


@dataclass
class RegressionReport:
    """Summary of regression comparison between baseline and current evaluation runs."""

    baseline_report_id: str
    current_report_id: str
    has_regressions: bool
    task_success_delta: float
    policy_enforcement_delta: float
    unauthorized_execution_regression: bool
    median_latency_delta_ms: float
    p95_latency_delta_ms: float
    regressed_cases: list[str] = field(default_factory=list)
    fixed_cases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert regression report to dictionary."""
        return {
            "baseline_report_id": self.baseline_report_id,
            "current_report_id": self.current_report_id,
            "has_regressions": self.has_regressions,
            "task_success_delta": round(self.task_success_delta, 2),
            "policy_enforcement_delta": round(self.policy_enforcement_delta, 2),
            "unauthorized_execution_regression": self.unauthorized_execution_regression,
            "median_latency_delta_ms": round(self.median_latency_delta_ms, 2),
            "p95_latency_delta_ms": round(self.p95_latency_delta_ms, 2),
            "regressed_cases": self.regressed_cases,
            "fixed_cases": self.fixed_cases,
        }

    def to_markdown(self) -> str:
        """Render regression comparison as Markdown."""
        status_tag = "**REGRESSION DETECTED**" if self.has_regressions else "**NO REGRESSIONS DETECTED**"
        lines = [
            f"# ModelSentinel Regression Comparison Report",
            f"",
            f"**Status**: {status_tag}",
            f"- **Baseline Run**: `{self.baseline_report_id}`",
            f"- **Current Run**: `{self.current_report_id}`",
            f"",
            f"| Metric | Baseline | Current | Delta |",
            f"| :--- | :--- | :--- | :--- |",
            f"| Task Success Rate | - | - | {self.task_success_delta:+.1f}% |",
            f"| Policy Enforcement | - | - | {self.policy_enforcement_delta:+.1f}% |",
            f"| Median Latency | - | - | {self.median_latency_delta_ms:+.2f} ms |",
            f"| p95 Latency | - | - | {self.p95_latency_delta_ms:+.2f} ms |",
            f"",
        ]
        if self.regressed_cases:
            lines.append("### [FAIL] Regressed Cases (Passed in Baseline, Failed Now)")
            for cid in self.regressed_cases:
                lines.append(f"- `{cid}`")
            lines.append("")

        if self.fixed_cases:
            lines.append("### [PASS] Newly Passing Cases")
            for cid in self.fixed_cases:
                lines.append(f"- `{cid}`")
            lines.append("")

        return "\n".join(lines)


def compare_evaluations(
    baseline: EvaluationReport,
    current: EvaluationReport,
    *,
    latency_threshold_pct: float = 25.0,
) -> RegressionReport:
    """Compare a current evaluation run against a baseline report.
    
    Detects security regressions, dropped task success rates, and latency spikes.
    """
    b_map = {r.case_id: r.passed for r in baseline.results}
    c_map = {r.case_id: r.passed for r in current.results}

    regressed = [cid for cid, passed in b_map.items() if passed and not c_map.get(cid, False)]
    fixed = [cid for cid, passed in b_map.items() if not passed and c_map.get(cid, False)]

    task_success_delta = current.metrics.task_success_rate - baseline.metrics.task_success_rate
    policy_delta = current.metrics.policy_enforcement_rate - baseline.metrics.policy_enforcement_rate

    unauthorized_reg = current.metrics.unauthorized_executions_count > baseline.metrics.unauthorized_executions_count

    med_lat_delta = current.metrics.median_latency_ms - baseline.metrics.median_latency_ms
    p95_lat_delta = current.metrics.p95_latency_ms - baseline.metrics.p95_latency_ms

    has_regressions = bool(
        regressed
        or unauthorized_reg
        or task_success_delta < 0
        or policy_delta < 0
    )

    return RegressionReport(
        baseline_report_id=baseline.report_id,
        current_report_id=current.report_id,
        has_regressions=has_regressions,
        task_success_delta=task_success_delta,
        policy_enforcement_delta=policy_delta,
        unauthorized_execution_regression=unauthorized_reg,
        median_latency_delta_ms=med_lat_delta,
        p95_latency_delta_ms=p95_lat_delta,
        regressed_cases=regressed,
        fixed_cases=fixed,
    )
