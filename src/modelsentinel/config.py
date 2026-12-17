"""Trusted configuration for ModelSentinel runtime."""

from dataclasses import dataclass, field
from modelsentinel.policies import PolicyConfig


@dataclass
class RuntimeConfig:
    """Trusted runtime configuration controlling execution limits and security policies.
    
    Security rule: Model responses cannot modify or elevate this configuration.
    """

    # Policy controls
    policy: PolicyConfig = field(default_factory=PolicyConfig)

    # Bounded execution limits
    max_retries: int = 1
    max_tool_calls: int = 5
    timeout_seconds: float = 30.0
    max_output_bytes: int = 100_000
    retry_backoff_seconds: float = 0.0

    # Tracing & privacy controls
    log_prompts: bool = True
    redact_secrets: bool = True

    @classmethod
    def default(cls) -> "RuntimeConfig":
        """Default balanced configuration."""
        return cls()

    @classmethod
    def strict(cls) -> "RuntimeConfig":
        """Strict configuration with zero retries, tight limits, and restricted permissions."""
        return cls(
            policy=PolicyConfig(
                allowed_tools=set(),
                granted_permissions=set(),
            ),
            max_retries=0,
            max_tool_calls=1,
            timeout_seconds=10.0,
        )
