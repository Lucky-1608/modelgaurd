"""Structured audit tracing and observability with secret redaction."""

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Sequence

# Regex patterns for detecting and redacting sensitive credentials
SECRET_PATTERNS = [
    (re.compile(r"sk-[a-zA-Z0-9_\-]{16,}", re.IGNORECASE), "sk-[REDACTED]"),
    (re.compile(r"bearer\s+[a-zA-Z0-9_\-\.]{16,}", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"api[_\-]?key['\":\s=]+['\"]?([a-zA-Z0-9_\-]{12,})['\"]?", re.IGNORECASE), "api_key=[REDACTED]"),
    (re.compile(r"password['\":\s=]+['\"]?([^'\"\s]+)['\"]?", re.IGNORECASE), "password=[REDACTED]"),
]


def redact_secrets_from_value(value: Any) -> Any:
    """Recursively scrub secrets and API keys from data before writing to traces."""
    if isinstance(value, str):
        result = value
        for pattern, replacement in SECRET_PATTERNS:
            result = pattern.sub(replacement, result)
        return result
    elif isinstance(value, dict):
        sanitized = {}
        for k, v in value.items():
            if any(term in k.lower() for term in ("api_key", "secret", "password", "token", "auth")):
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = redact_secrets_from_value(v)
        return sanitized
    elif isinstance(value, (list, tuple)):
        return [redact_secrets_from_value(item) for item in value]
    return value


@dataclass
class TraceEvent:
    """A single auditable event in the request lifecycle."""

    event_id: str
    event_type: str
    timestamp: float
    duration_ms: float = 0.0
    status: str = "success"  # success, failure, denied, approval_required, info
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert event to dictionary."""
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
            "details": self.details,
        }


class ExecutionTrace:
    """Complete structured audit trace for a ModelSentinel invocation."""

    def __init__(
        self,
        trace_id: str | None = None,
        *,
        log_prompts: bool = True,
        redact_secrets: bool = True,
    ) -> None:
        self.trace_id = trace_id or str(uuid.uuid4())
        self.start_time = time.perf_counter()
        self.log_prompts = log_prompts
        self.redact_secrets = redact_secrets
        self.events: list[TraceEvent] = []

    def record(
        self,
        event_type: str,
        *,
        status: str = "success",
        duration_ms: float = 0.0,
        **details: Any,
    ) -> TraceEvent:
        """Record an event into the trace."""
        clean_details = dict(details)

        # Conditionally omit prompt text if disabled
        if not self.log_prompts:
            clean_details.pop("prompt", None)
            clean_details.pop("messages", None)

        # Scrub secrets if enabled
        if self.redact_secrets:
            clean_details = redact_secrets_from_value(clean_details)

        event = TraceEvent(
            event_id=f"evt_{len(self.events) + 1:03d}_{uuid.uuid4().hex[:6]}",
            event_type=event_type,
            timestamp=time.time(),
            duration_ms=duration_ms,
            status=status,
            details=clean_details,
        )
        self.events.append(event)
        return event

    @property
    def total_duration_ms(self) -> float:
        """Total elapsed time since trace initiation."""
        return (time.perf_counter() - self.start_time) * 1000.0

    def get_events(self, event_type: str | None = None) -> list[TraceEvent]:
        """Filter events by type."""
        if event_type is None:
            return list(self.events)
        return [e for e in self.events if e.event_type == event_type]

    def to_dict(self) -> dict[str, Any]:
        """Convert entire trace into serializable dictionary."""
        return {
            "trace_id": self.trace_id,
            "total_duration_ms": round(self.total_duration_ms, 3),
            "event_count": len(self.events),
            "events": [e.to_dict() for e in self.events],
        }

    def export_json(self, indent: int = 2) -> str:
        """Export trace as formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent)
