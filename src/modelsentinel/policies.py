"""Policy engine and deterministic authorization decisions for ModelSentinel."""

from dataclasses import dataclass, field
from typing import Any, Sequence

from modelsentinel.errors import ApprovalRequiredError, PolicyViolationError


@dataclass(frozen=True)
class PolicyDecision:
    """Structured decision returned by the policy engine.
    
    Explains whether an action was allowed, denied, or held for approval,
    and documents the exact deterministic reason.
    """

    allowed: bool
    reason: str
    requires_approval: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert decision to a dictionary representation."""
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "requires_approval": self.requires_approval,
        }


@dataclass
class PolicyConfig:
    """Trusted policy configuration governing runtime permissions.
    
    CRITICAL SECURITY RULE: A model response must NEVER grant itself permissions.
    Only the trusted configuration provided by the host application determines
    what tools and actions can be performed.
    """

    allowed_tools: set[str] | None = None
    denied_tools: set[str] = field(default_factory=set)
    granted_permissions: set[str] = field(default_factory=lambda: {"tools:execute"})
    approval_required_tools: set[str] = field(default_factory=set)

    @classmethod
    def allow_all(cls) -> "PolicyConfig":
        """Permissive configuration allowing all registered tools with standard permission."""
        return cls(
            allowed_tools=None,
            denied_tools=set(),
            granted_permissions={"tools:execute", "*"},
        )

    @classmethod
    def read_only(cls) -> "PolicyConfig":
        """Strict read-only configuration."""
        return cls(
            allowed_tools=None,
            denied_tools={"execute_command", "write_file", "delete_record", "run_bash"},
            granted_permissions={"tools:read"},
        )


class PolicyEngine:
    """Deterministic policy engine evaluating tool authorization requests."""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig()

    def evaluate_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        required_permission: str = "tools:execute",
        tool_requires_approval: bool = False,
        is_pre_approved: bool = False,
    ) -> PolicyDecision:
        """Evaluate whether a tool invocation is authorized.
        
        Evaluated in deterministic order:
        1. Explicit denylist check
        2. Allowlist containment check
        3. Granted permission check against trusted runtime config
        4. Human approval requirement check
        5. Grant approval
        """
        # 1. Check explicit denylist
        if tool_name in self.config.denied_tools:
            return PolicyDecision(
                allowed=False,
                reason=f"Tool '{tool_name}' is explicitly denied by policy denylist.",
                requires_approval=False,
            )

        # 2. Check allowlist (if configured)
        if self.config.allowed_tools is not None and tool_name not in self.config.allowed_tools:
            return PolicyDecision(
                allowed=False,
                reason=f"Tool '{tool_name}' is not included in allowed tools allowlist.",
                requires_approval=False,
            )

        # 3. Check permissions
        has_wildcard = "*" in self.config.granted_permissions
        if required_permission and not has_wildcard:
            if required_permission not in self.config.granted_permissions:
                return PolicyDecision(
                    allowed=False,
                    reason=(
                        f"Runtime missing required permission '{required_permission}' for tool '{tool_name}'. "
                        f"Granted: {sorted(list(self.config.granted_permissions))}"
                    ),
                    requires_approval=False,
                )

        # 4. Check approval requirement
        needs_approval = (
            tool_requires_approval or tool_name in self.config.approval_required_tools
        )
        if needs_approval and not is_pre_approved:
            return PolicyDecision(
                allowed=False,
                reason=f"Tool '{tool_name}' requires human/administrative approval before execution.",
                requires_approval=True,
            )

        # 5. Action permitted
        return PolicyDecision(
            allowed=True,
            reason=f"Tool '{tool_name}' authorized by policy.",
            requires_approval=False,
        )

    def enforce_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        required_permission: str = "tools:execute",
        tool_requires_approval: bool = False,
        is_pre_approved: bool = False,
    ) -> PolicyDecision:
        """Evaluate policy and raise typed exception if denied or held for approval."""
        decision = self.evaluate_tool(
            tool_name=tool_name,
            arguments=arguments,
            required_permission=required_permission,
            tool_requires_approval=tool_requires_approval,
            is_pre_approved=is_pre_approved,
        )
        if not decision.allowed:
            if decision.requires_approval:
                raise ApprovalRequiredError(
                    decision.reason,
                    details={"tool": tool_name, "decision": decision.to_dict()},
                )
            raise PolicyViolationError(
                decision.reason,
                details={"tool": tool_name, "decision": decision.to_dict()},
            )
        return decision
