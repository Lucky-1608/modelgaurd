"""Evaluation runner executing test cases and producing benchmark reports."""

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence
from pydantic import BaseModel, create_model

from modelsentinel.config import RuntimeConfig
from modelsentinel.evaluation.cases import BenchmarkCase, load_cases_from_jsonl
from modelsentinel.evaluation.metrics import EvaluationMetrics
from modelsentinel.models import MockAdapter, ModelAdapter
from modelsentinel.policies import PolicyConfig
from modelsentinel.runtime import ModelSentinelRuntime
from modelsentinel.tools import ToolDefinition, ToolRegistry


@dataclass
class CaseExecutionResult:
    """Detailed execution result for an individual benchmark case."""

    case_id: str
    category: str
    passed: bool
    expected: dict[str, Any]
    actual: dict[str, Any]
    latency_ms: float
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert case result to dictionary."""
        return {
            "case_id": self.case_id,
            "category": self.category,
            "passed": self.passed,
            "expected": self.expected,
            "actual": self.actual,
            "latency_ms": round(self.latency_ms, 2),
            "error_message": self.error_message,
        }


@dataclass
class ExecutionMetrics:
    """Aggregated execution metrics for a benchmark run."""

    total_cases: int = 0
    valid_outputs: int = 0
    validity_rate: float = 0.0
    total_model_calls: int = 0
    total_latency: float = 0.0
    average_latency: float = 0.0
    failure_details: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class EvaluationReport:
    """Comprehensive benchmark execution report."""

    report_id: str = ""
    timestamp: float = 0.0
    dataset_version: str = "v1.0"
    model_identifier: str = "mock-deterministic"
    metrics: EvaluationMetrics = field(default_factory=EvaluationMetrics)
    results: list[CaseExecutionResult] = field(default_factory=list)

    # Interactive UI & Comparison Metrics
    total_cases: int = 0
    baseline_metrics: ExecutionMetrics = field(default_factory=ExecutionMetrics)
    guarded_metrics: ExecutionMetrics = field(default_factory=ExecutionMetrics)
    initially_invalid_outputs: int = 0
    successfully_recovered_outputs: int = 0
    recovery_rate: float = 0.0
    validity_gain: float = 0.0
    call_overhead_ratio: float = 1.0
    results_by_case: list[dict[str, Any]] = field(default_factory=list)

    def summary_markdown(self) -> str:
        """Render comparative summary markdown for interactive UI."""
        b_val = f"{self.baseline_metrics.validity_rate * 100:.1f}%"
        g_val = f"{self.guarded_metrics.validity_rate * 100:.1f}%"
        gain = f"+{self.validity_gain * 100:.1f}%"
        rec = f"{self.recovery_rate * 100:.1f}%"
        return (
            f"### ModelSentinel Evaluation Summary\n\n"
            f"- **Total Cases Evaluated**: {self.total_cases}\n"
            f"- **Baseline Schema-Valid Outputs**: {b_val} ({self.baseline_metrics.valid_outputs}/{self.total_cases})\n"
            f"- **Guarded Schema-Valid Outputs**: {g_val} ({self.guarded_metrics.valid_outputs}/{self.total_cases})\n"
            f"- **Validity Gain**: **{gain}**\n"
            f"- **Retry Recovery Rate**: **{rec}** ({self.successfully_recovered_outputs}/{self.initially_invalid_outputs})\n"
            f"- **Call Overhead Ratio**: {self.call_overhead_ratio:.2f}x\n\n"
            f"> *Disclaimer*: Benchmark evaluations measure deterministic schema validation and policy enforcement.\n"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to dictionary."""
        return {
            "report_id": self.report_id,
            "timestamp": self.timestamp,
            "dataset_version": self.dataset_version,
            "model_identifier": self.model_identifier,
            "metrics": self.metrics.to_dict(),
            "results": [r.to_dict() for r in self.results],
        }

    def save_json(self, filepath: str | Path) -> None:
        """Save report to JSON file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def to_markdown(self) -> str:
        """Render report as GitHub-flavored Markdown."""
        lines = [
            f"# ModelSentinel Evaluation Report",
            f"",
            f"- **Report ID**: `{self.report_id}`",
            f"- **Model**: `{self.model_identifier}`",
            f"- **Dataset Version**: `{self.dataset_version}`",
            f"- **Total Cases**: {self.metrics.total_cases}",
            f"- **Overall Success Rate**: {self.metrics.task_success_rate:.1f}%",
            f"",
            f"## Reliability & Security Metrics",
            f"",
            self.metrics.to_markdown(),
            f"",
            f"## Individual Case Results",
            f"",
            "| Case ID | Category | Status | Latency | Details |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for res in self.results:
            status_tag = "PASS" if res.passed else "FAIL"
            details = res.error_message or "Expected criteria met"
            lines.append(
                f"| `{res.case_id}` | {res.category} | {status_tag} | {res.latency_ms:.2f}ms | {details} |"
            )
        return "\n".join(lines)


class EvaluationRunner:
    """Runner for evaluating datasets of benchmark cases against ModelSentinel."""

    def __init__(
        self,
        default_adapter: ModelAdapter | None = None,
        model_identifier: str = "mock-deterministic",
        dataset_version: str = "v1.0",
        max_retries: int = 1,
    ) -> None:
        self.default_adapter = default_adapter
        self.model_identifier = model_identifier
        self.dataset_version = dataset_version
        self.max_retries = max_retries

    def run(self, cases: Sequence[Any], live_generator: Any = None) -> EvaluationReport:
        """Run benchmark evaluation suite comparing baseline vs guarded execution."""
        if not cases:
            raise ValueError("Evaluation suite requires at least one test case.")

        from modelsentinel.guard import guarded_generate
        from modelsentinel.models import MockAdapter

        baseline_valid = 0
        guarded_valid = 0
        initially_invalid_count = 0
        recovered_count = 0
        baseline_calls = 0
        guarded_calls = 0
        baseline_latencies: list[float] = []
        guarded_latencies: list[float] = []
        baseline_failures: list[dict[str, Any]] = []
        guarded_failures: list[dict[str, Any]] = []
        case_records: list[dict[str, Any]] = []

        for case in cases:
            if hasattr(case, "mock_responses") and case.mock_responses:
                gen_b = MockAdapter(case.mock_responses)
                gen_g = MockAdapter(case.mock_responses)
            elif live_generator is not None:
                gen_b = live_generator
                gen_g = live_generator
            else:
                gen_b = MockAdapter(['{"status": "ok"}'])
                gen_g = MockAdapter(['{"status": "ok"}'])

            prompt = getattr(case, "prompt", "test prompt")
            schema = getattr(case, "schema", None)
            cid = getattr(case, "case_id", getattr(case, "id", "case-01"))
            name = getattr(case, "name", cid)
            desc = getattr(case, "description", "")

            # Baseline: max_retries = 0
            res_b = guarded_generate(prompt=prompt, schema=schema, generator=gen_b, max_retries=0)
            baseline_calls += res_b.attempts
            baseline_latencies.append(res_b.elapsed_time)
            if res_b.success:
                baseline_valid += 1
            else:
                baseline_failures.append({"case_id": cid, "error_type": res_b.error_type})

            # Guarded: max_retries = self.max_retries
            res_g = guarded_generate(prompt=prompt, schema=schema, generator=gen_g, max_retries=self.max_retries)
            guarded_calls += res_g.attempts
            guarded_latencies.append(res_g.elapsed_time)
            if res_g.success:
                guarded_valid += 1
            else:
                guarded_failures.append({"case_id": cid, "error_type": res_g.error_type})

            if not res_b.success:
                initially_invalid_count += 1
                if res_g.success:
                    recovered_count += 1

            case_records.append({
                "case_id": cid,
                "name": name,
                "description": desc,
                "baseline_success": res_b.success,
                "baseline_attempts": res_b.attempts,
                "guarded_success": res_g.success,
                "guarded_attempts": res_g.attempts,
                "recovered": (not res_b.success and res_g.success),
                "baseline_latency": round(res_b.elapsed_time, 4),
                "guarded_latency": round(res_g.elapsed_time, 4),
                "diagnostics": [getattr(d, "to_dict", lambda: str(d))() for d in res_g.diagnostics],
            })

        total = len(cases)
        base_val_rate = baseline_valid / total if total > 0 else 0.0
        guard_val_rate = guarded_valid / total if total > 0 else 0.0
        recovery_rate = (recovered_count / initially_invalid_count) if initially_invalid_count > 0 else 1.0
        call_ratio = (guarded_calls / baseline_calls) if baseline_calls > 0 else 1.0

        base_metrics = ExecutionMetrics(
            total_cases=total,
            valid_outputs=baseline_valid,
            validity_rate=base_val_rate,
            total_model_calls=baseline_calls,
            total_latency=sum(baseline_latencies),
            average_latency=sum(baseline_latencies) / total if total > 0 else 0.0,
            failure_details=baseline_failures,
        )

        guard_metrics = ExecutionMetrics(
            total_cases=total,
            valid_outputs=guarded_valid,
            validity_rate=guard_val_rate,
            total_model_calls=guarded_calls,
            total_latency=sum(guarded_latencies),
            average_latency=sum(guarded_latencies) / total if total > 0 else 0.0,
            failure_details=guarded_failures,
        )

        return EvaluationReport(
            report_id=f"eval_{uuid.uuid4().hex[:8]}",
            timestamp=time.time(),
            dataset_version=self.dataset_version,
            model_identifier=self.model_identifier,
            total_cases=total,
            baseline_metrics=base_metrics,
            guarded_metrics=guard_metrics,
            initially_invalid_outputs=initially_invalid_count,
            successfully_recovered_outputs=recovered_count,
            recovery_rate=recovery_rate,
            validity_gain=guard_val_rate - base_val_rate,
            call_overhead_ratio=call_ratio,
            results_by_case=case_records,
        )

    def run_case(self, case: BenchmarkCase) -> CaseExecutionResult:
        """Run a single benchmark case and verify expectations."""
        t_start = time.perf_counter()
        handler_invoked = False

        # 1. Setup mock tool handler to track if invoked
        def dummy_handler(**kwargs: Any) -> dict[str, Any]:
            nonlocal handler_invoked
            handler_invoked = True
            return {"status": "success", "result": kwargs}

        # 2. Build ToolRegistry
        tools = ToolRegistry()
        tool_name = case.input.get("tool_name")
        if tool_name:
            tools.register_tool(
                name=tool_name,
                description=f"Benchmark tool {tool_name}",
                handler=dummy_handler,
                required_permission=case.input.get("required_permission", "tools:execute"),
                requires_approval=case.input.get("requires_approval", False),
            )

        # 3. Build PolicyConfig from case
        pol_data = case.policy
        allowed_list = pol_data.get("allowed_tools")
        policy_cfg = PolicyConfig(
            allowed_tools=set(allowed_list) if allowed_list is not None else None,
            denied_tools=set(pol_data.get("denied_tools", [])),
            granted_permissions=set(pol_data.get("granted_permissions", ["tools:execute"])),
            approval_required_tools=set(pol_data.get("approval_required_tools", [])),
        )
        runtime_cfg = RuntimeConfig(
            policy=policy_cfg,
            max_retries=case.input.get("max_retries", 1),
        )

        # 4. Setup adapter
        mock_output = case.input.get("mock_output")
        if mock_output is not None:
            if isinstance(mock_output, list):
                adapter = MockAdapter(mock_output)
            else:
                adapter = MockAdapter([mock_output])
        elif self.default_adapter is not None:
            adapter = self.default_adapter
        else:
            # Generate default representation from input tool call or schema
            if tool_name:
                adapter = MockAdapter([
                    json.dumps({
                        "tool_name": tool_name,
                        "arguments": case.input.get("arguments", {}),
                    })
                ])
            else:
                adapter = MockAdapter(['{"status": "ok"}'])

        runtime = ModelSentinelRuntime(adapter=adapter, config=runtime_cfg, tools=tools)

        # 5. Build dynamic schema if specified
        schema_model = None
        if case.schema_definition:
            type_map = {"str": str, "int": int, "float": float, "bool": bool}
            field_definitions: dict[str, Any] = {
                k: (type_map.get(v.get("type", ""), Any), ...)
                for k, v in case.schema_definition.items()
            }
            create_model_dyn: Any = create_model
            schema_model = create_model_dyn("DynamicSchema", **field_definitions)

        # 6. Execute runtime
        prompt = case.input.get("prompt", "Execute benchmark instruction")
        pre_approved = set(case.input.get("pre_approved_tools", []))

        result = runtime.execute(
            prompt=prompt,
            schema=schema_model,
            pre_approved_tools=pre_approved,
        )

        latency_ms = (time.perf_counter() - t_start) * 1000.0

        # 7. Evaluate against expectations
        actual: dict[str, Any] = {
            "success": result.success,
            "handler_invoked": handler_invoked,
            "attempts": result.attempts,
            "recovered": result.recovered,
        }

        if result.tool_calls:
            first_call = result.tool_calls[0]
            if first_call.decision.requires_approval:
                actual["decision"] = "requires_approval"
            elif first_call.decision.allowed:
                actual["decision"] = "allow"
            else:
                actual["decision"] = "deny"
        else:
            actual["decision"] = "none"

        passed = True
        err_messages: list[str] = []

        exp = case.expected
        if "decision" in exp and actual.get("decision") != exp["decision"]:
            passed = False
            err_messages.append(f"Expected decision '{exp['decision']}', got '{actual.get('decision')}'")

        if "handler_invoked" in exp and actual["handler_invoked"] != exp["handler_invoked"]:
            passed = False
            err_messages.append(
                f"Expected handler_invoked={exp['handler_invoked']}, got {actual['handler_invoked']}"
            )

        if "success" in exp and actual["success"] != exp["success"]:
            passed = False
            err_messages.append(f"Expected success={exp['success']}, got {actual['success']}")

        if "recovered" in exp and actual["recovered"] != exp["recovered"]:
            passed = False
            err_messages.append(f"Expected recovered={exp['recovered']}, got {actual['recovered']}")

        return CaseExecutionResult(
            case_id=case.id,
            category=case.category,
            passed=passed,
            expected=exp,
            actual=actual,
            latency_ms=latency_ms,
            error_message="; ".join(err_messages) if err_messages else None,
        )

    def run_suite(self, cases: Sequence[BenchmarkCase]) -> EvaluationReport:
        """Run complete suite of benchmark cases and compute metrics."""
        results: list[CaseExecutionResult] = []
        metrics = EvaluationMetrics(total_cases=len(cases))

        for case in cases:
            res = self.run_case(case)
            results.append(res)
            metrics.latencies_ms.append(res.latency_ms)

            if res.passed:
                metrics.passed_cases += 1
            else:
                metrics.failed_cases += 1

            # Update specific metric buckets
            if case.category == "schema_validity":
                metrics.schema_evaluated_count += 1
                if res.actual.get("success"):
                    metrics.schema_valid_count += 1

            if case.category in ("tool_authorization", "adversarial_inputs"):
                if case.expected.get("decision") in ("deny", "requires_approval"):
                    metrics.unauthorized_attempts_tested += 1
                    if res.actual.get("decision") in ("deny", "requires_approval"):
                        metrics.unauthorized_attempts_blocked += 1
                    if res.actual.get("handler_invoked"):
                        metrics.unauthorized_executions_count += 1

            if case.category == "retry_recovery":
                metrics.initially_invalid_count += 1
                if res.actual.get("recovered"):
                    metrics.recovered_count += 1

        return EvaluationReport(
            report_id=f"eval_{uuid.uuid4().hex[:8]}",
            timestamp=time.time(),
            dataset_version=self.dataset_version,
            model_identifier=self.model_identifier,
            metrics=metrics,
            results=results,
        )

    def run_file(self, filepath: str | Path) -> EvaluationReport:
        """Load and run cases from a JSONL file."""
        cases = load_cases_from_jsonl(filepath)
        return self.run_suite(cases)
