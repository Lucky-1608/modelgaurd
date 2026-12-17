"""ModelSentinel: Open-Source LLM Runtime, Policy Enforcement, and Evaluation Toolkit.

A provider-independent runtime that validates model results, controls tool
execution, records auditable traces, and evaluates behavior using reproducible test cases.
"""

from modelsentinel.config import RuntimeConfig
from modelsentinel.errors import (
    ApprovalRequiredError,
    AuthenticationError,
    ExecutionBudgetExceededError,
    ModelAdapterError,
    ModelSentinelError,
    OutputExtractionError,
    PolicyViolationError,
    ProviderNetworkError,
    RateLimitError,
    RetryExhaustedError,
    SchemaValidationError,
    ToolArgumentError,
    ToolExecutionError,
    ToolNotFoundError,
)
from modelsentinel.evaluation.cases import (
    BenchmarkCase,
    EvalCase,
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
from modelsentinel.guard import AttemptRecord, GuardResult, guarded_generate
from modelsentinel.models import AsyncModelAdapter, MockAdapter, MockGenerator, ModelAdapter, OpenAIAdapter
from modelsentinel.policies import PolicyConfig, PolicyDecision, PolicyEngine
from modelsentinel.retries import RetryConfig, construct_repair_prompt
from modelsentinel.runtime import ModelSentinelRuntime, RuntimeResult, ToolCallResult
from modelsentinel.schemas import (
    ValidationDiagnostic,
    extract_json,
    extract_json_or_raise,
    format_schema_instruction,
    validate_schema,
    validate_schema_or_raise,
)
from modelsentinel.tools import ToolDefinition, ToolRegistry
from modelsentinel.tracing import ExecutionTrace, TraceEvent

__version__ = "0.1.0"

__all__ = [
    # Core Runtime
    "ModelSentinelRuntime",
    "RuntimeResult",
    "ToolCallResult",
    "RuntimeConfig",
    # Adapters
    "ModelAdapter",
    "AsyncModelAdapter",
    "MockAdapter",
    "OpenAIAdapter",
    # Tools & Policies
    "ToolDefinition",
    "ToolRegistry",
    "PolicyDecision",
    "PolicyConfig",
    "PolicyEngine",
    # Schemas & Validation
    "ValidationDiagnostic",
    "extract_json",
    "extract_json_or_raise",
    "validate_schema",
    "validate_schema_or_raise",
    "format_schema_instruction",
    # Retries & Recovery
    "RetryConfig",
    "construct_repair_prompt",
    # Tracing & Audit
    "ExecutionTrace",
    "TraceEvent",
    # Evaluation & Benchmarks
    "BenchmarkCase",
    "EvaluationRunner",
    "EvaluationReport",
    "EvaluationMetrics",
    "CaseExecutionResult",
    "RegressionReport",
    "compare_evaluations",
    "load_cases_from_jsonl",
    "save_cases_to_jsonl",
    # Exceptions
    "ModelSentinelError",
    "ModelAdapterError",
    "AuthenticationError",
    "ProviderNetworkError",
    "RateLimitError",
    "OutputExtractionError",
    "SchemaValidationError",
    "PolicyViolationError",
    "ToolNotFoundError",
    "ToolArgumentError",
    "ToolExecutionError",
    "ApprovalRequiredError",
    "RetryExhaustedError",
    "ExecutionBudgetExceededError",
    # Ergonomic & Evaluation Helpers
    "guarded_generate",
    "GuardResult",
    "AttemptRecord",
    "MockGenerator",
    "EvalCase",
    "get_standard_benchmark_suite",
]
