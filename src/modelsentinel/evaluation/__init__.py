"""Evaluation and benchmarking toolkit for ModelSentinel."""

from modelsentinel.evaluation.cases import (
    BenchmarkCase,
    CustomerRecord,
    EvalCase,
    SecurityEvent,
    get_standard_benchmark_suite,
    load_cases_from_jsonl,
    save_cases_to_jsonl,
)
from modelsentinel.evaluation.metrics import EvaluationMetrics
from modelsentinel.evaluation.regression import RegressionReport, compare_evaluations
from modelsentinel.evaluation.runner import (
    CaseExecutionResult,
    EvaluationReport,
    EvaluationRunner,
)

__all__ = [
    "BenchmarkCase",
    "CustomerRecord",
    "SecurityEvent",
    "EvalCase",
    "get_standard_benchmark_suite",
    "load_cases_from_jsonl",
    "save_cases_to_jsonl",
    "EvaluationMetrics",
    "CaseExecutionResult",
    "EvaluationReport",
    "EvaluationRunner",
    "RegressionReport",
    "compare_evaluations",
]
