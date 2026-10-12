"""ModelGuard: Open-Source LLM Reliability Harness.

Provides structured-output validation, bounded recovery using feedback,
and reproducible evaluation for language models.
"""

from modelguard.exceptions import (
    AuthenticationError,
    JSONExtractionError,
    ModelGuardError,
    ProviderError,
    RetryLimitExceededError,
    SchemaValidationError,
)
from modelguard.evaluation import (
    EvalCase,
    EvaluationReport,
    EvaluationRunner,
    ExecutionMetrics,
    get_standard_benchmark_suite,
)
from modelguard.extractor import extract_json, extract_json_or_raise
from modelguard.guard import guarded_generate
from modelguard.models import AttemptRecord, GuardResult, ValidationDiagnostic
from modelguard.providers.base import BaseGenerator
from modelguard.providers.mock import MockGenerator
from modelguard.providers.openai_adapter import OpenAIAdapter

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
    "ModelGuardError",
    "JSONExtractionError",
    "SchemaValidationError",
    "RetryLimitExceededError",
    "ProviderError",
    "AuthenticationError",
]
