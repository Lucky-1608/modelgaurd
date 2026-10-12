"""ModelSentinel: Open-Source LLM Reliability Harness.

Provides structured-output validation, bounded recovery using feedback,
and reproducible evaluation for language models.
"""

from modelsentinel.exceptions import (
    AuthenticationError,
    JSONExtractionError,
    ModelGuardError,
    ModelSentinelError,
    ProviderError,
    RetryLimitExceededError,
    SchemaValidationError,
)
from modelsentinel.evaluation import (
    EvalCase,
    EvaluationReport,
    EvaluationRunner,
    ExecutionMetrics,
    get_standard_benchmark_suite,
)
from modelsentinel.extractor import extract_json, extract_json_or_raise
from modelsentinel.guard import guarded_generate
from modelsentinel.models import AttemptRecord, GuardResult, ValidationDiagnostic
from modelsentinel.providers.base import BaseGenerator
from modelsentinel.providers.mock import MockGenerator
from modelsentinel.providers.openai_adapter import OpenAIAdapter

__version__ = "0.1.0"

__all__ = [
    "guarded_generate",
    "GuardResult",
    "ValidationDiagnostic",
    "AttemptRecord",
    "extract_json",
    "extract_json_or_raise",
    "BaseGenerator",
    "MockGenerator",
    "OpenAIAdapter",
    "EvalCase",
    "EvaluationRunner",
    "EvaluationReport",
    "ExecutionMetrics",
    "get_standard_benchmark_suite",
    "ModelSentinelError",
    "ModelGuardError",
    "JSONExtractionError",
    "SchemaValidationError",
    "RetryLimitExceededError",
    "ProviderError",
    "AuthenticationError",
]
