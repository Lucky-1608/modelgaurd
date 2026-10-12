"""Result data structures and diagnostic models for ModelSentinel."""

from dataclasses import dataclass, field
from typing import Any, Dict, Generic, List, Optional, TypeVar
import json

T = TypeVar("T")


@dataclass
class ValidationDiagnostic:
    """Structured diagnostic information for a single validation or extraction error."""

    path: str
    message: str
    error_type: str
    input_value: Any = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert diagnostic to JSON-serializable dictionary."""
        return {
            "path": self.path,
            "message": self.message,
            "error_type": self.error_type,
            "input_value": str(self.input_value) if self.input_value is not None else None,
        }

    def format_line(self) -> str:
        """Format as human-readable feedback line."""
        loc = f"Field '{self.path}'" if self.path else "Root schema"
        return f"- {loc}: {self.message} (type: {self.error_type})"


@dataclass
class AttemptRecord:
    """Detailed record of a single generation and validation attempt."""

    attempt_number: int
    prompt: str
    raw_output: str
    success: bool
    diagnostics: List[ValidationDiagnostic] = field(default_factory=list)
    extracted_data: Optional[Any] = None
    duration_seconds: float = 0.0
    error_type: Optional[str] = None
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to JSON-serializable dictionary."""
        return {
            "attempt_number": self.attempt_number,
            "raw_output": self.raw_output,
            "success": self.success,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "extracted_data": self.extracted_data,
            "duration_seconds": round(self.duration_seconds, 4),
            "error_type": self.error_type,
            "error_message": self.error_message,
        }


@dataclass
class GuardResult(Generic[T]):
    """Structured result returned by ModelSentinel's guarded generation."""

    success: bool
    data: Optional[T] = None
    raw_output: str = ""
    attempts: int = 0
    diagnostics: List[ValidationDiagnostic] = field(default_factory=list)
    history: List[AttemptRecord] = field(default_factory=list)
    elapsed_time: float = 0.0
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    recovered: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to comprehensive dictionary representation."""
        data_dict = None
        if self.data is not None:
            if hasattr(self.data, "model_dump"):
                data_dict = self.data.model_dump()
            elif hasattr(self.data, "dict"):
                data_dict = self.data.dict()
            else:
                data_dict = str(self.data)

        return {
            "success": self.success,
            "data": data_dict,
            "raw_output": self.raw_output,
            "attempts": self.attempts,
            "recovered": self.recovered,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "history": [h.to_dict() for h in self.history],
            "elapsed_time": round(self.elapsed_time, 4),
            "error_type": self.error_type,
            "error_message": self.error_message,
        }

    def summary(self) -> str:
        """Produce a human-readable one-line summary of outcome."""
        status = "SUCCESS" if self.success else f"FAILED ({self.error_type or 'UNKNOWN'})"
        recovery_tag = " [RECOVERED]" if self.recovered else ""
        return (
            f"ModelSentinel Result: {status}{recovery_tag} | "
            f"Attempts: {self.attempts} | "
            f"Latency: {self.elapsed_time:.3f}s | "
            f"Diagnostics: {len(self.diagnostics)}"
        )
