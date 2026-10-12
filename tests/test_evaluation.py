"""Unit tests for the ModelSentinel evaluation framework."""

import pytest
from modelsentinel.evaluation import (
    CustomerRecord,
    EvalCase,
    EvaluationRunner,
    get_standard_benchmark_suite,
)
from modelsentinel.providers.mock import MockGenerator


def test_standard_benchmark_suite_execution():
    """Verify standard benchmark suite executes deterministically without API keys."""
    suite = get_standard_benchmark_suite()
    assert len(suite) == 8

    runner = EvaluationRunner(max_retries=1)
    report = runner.run(suite)

    assert report.total_cases == 8
    # In the standard suite:
    # Cases 1 & 2 pass initially (2)
    # Cases 3, 4, 5, 6 fail initially but recover (4)
    # Cases 7 & 8 fail initially and fail retry (2)
    assert report.baseline_metrics.valid_outputs == 2
    assert report.baseline_metrics.validity_rate == 0.25

    assert report.guarded_metrics.valid_outputs == 6
    assert report.guarded_metrics.validity_rate == 0.75

    assert report.initially_invalid_outputs == 6
    assert report.successfully_recovered_outputs == 4
    # Recovery rate: 4 / 6 = 0.6667
    assert pytest.approx(report.recovery_rate, 0.01) == 0.6667
    assert pytest.approx(report.validity_gain, 0.01) == 0.50

    # Total calls:
    # Baseline: 8 calls (1 call per case)
    assert report.baseline_metrics.total_model_calls == 8
    # Guarded:
    # cases 1,2: 1 call each (2)
    # cases 3,4,5,6,7,8: 2 calls each (12)
    # total = 14 calls
    assert report.guarded_metrics.total_model_calls == 14
    assert pytest.approx(report.call_overhead_ratio, 0.01) == 1.75

    # Latencies
    assert report.baseline_metrics.total_latency >= 0.0
    assert report.guarded_metrics.total_latency >= 0.0

    # Failures recorded
    assert len(report.baseline_metrics.failure_details) == 6
    assert len(report.guarded_metrics.failure_details) == 2


def test_report_serialization_and_markdown():
    """Verify dictionary serialization and markdown formatting."""
    suite = get_standard_benchmark_suite()[:2]
    runner = EvaluationRunner(max_retries=1)
    report = runner.run(suite)

    data = report.to_dict()
    assert "baseline" in data
    assert "guarded" in data
    assert "recovery_rate" in data
    assert "results_by_case" in data

    md = report.summary_markdown()
    assert "ModelSentinel Evaluation Summary" in md
    assert "Schema-Valid Outputs" in md
    assert "Disclaimer" in md


def test_empty_case_list_raises_value_error():
    """Verify empty case list validation."""
    runner = EvaluationRunner()
    with pytest.raises(ValueError) as exc:
        runner.run([])
    assert "requires at least one" in str(exc.value)


def test_custom_eval_cases_with_live_generator():
    """Verify EvaluationRunner supports dynamic custom generator."""
    custom_case = EvalCase(
        case_id="custom-1",
        name="Custom Case",
        prompt="Generate C999",
        schema=CustomerRecord,
        description="Custom case with callable",
        mock_responses=None,
    )

    def custom_gen(prompt: str) -> str:
        return '{"customer_id": "C999", "email": "custom@corp.com", "age": 30, "tier": "standard"}'

    runner = EvaluationRunner(max_retries=1)
    report = runner.run([custom_case], live_generator=custom_gen)

    assert report.total_cases == 1
    assert report.baseline_metrics.valid_outputs == 1
    assert report.guarded_metrics.valid_outputs == 1
    assert report.recovery_rate == 1.0
