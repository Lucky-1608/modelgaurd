"""Unit tests for policy evaluation and authorization decisions."""

import pytest
from modelsentinel.errors import ApprovalRequiredError, PolicyViolationError
from modelsentinel.policies import PolicyConfig, PolicyDecision, PolicyEngine


def test_policy_decision_dataclass() -> None:
    dec = PolicyDecision(allowed=True, reason="OK", requires_approval=False)
    assert dec.allowed is True
    assert dec.to_dict()["allowed"] is True


def test_policy_denylist_enforcement() -> None:
    cfg = PolicyConfig(
        allowed_tools={"read_file", "delete_file"},
        denied_tools={"delete_file"},
    )
    engine = PolicyEngine(cfg)
    dec = engine.evaluate_tool("delete_file")
    assert dec.allowed is False
    assert "denied by policy denylist" in dec.reason


def test_policy_allowlist_enforcement() -> None:
    cfg = PolicyConfig(allowed_tools={"query_db"})
    engine = PolicyEngine(cfg)

    dec_allowed = engine.evaluate_tool("query_db")
    assert dec_allowed.allowed is True

    dec_denied = engine.evaluate_tool("drop_db")
    assert dec_denied.allowed is False
    assert "not included in allowed tools" in dec_denied.reason


def test_policy_permission_check() -> None:
    cfg = PolicyConfig(
        allowed_tools={"admin_task"},
        granted_permissions={"user:read"},
    )
    engine = PolicyEngine(cfg)

    dec = engine.evaluate_tool("admin_task", required_permission="admin:write")
    assert dec.allowed is False
    assert "missing required permission 'admin:write'" in dec.reason


def test_policy_approval_gate() -> None:
    cfg = PolicyConfig(
        allowed_tools={"wire_funds"},
        granted_permissions={"tools:execute"},
    )
    engine = PolicyEngine(cfg)

    # Without approval
    dec_held = engine.evaluate_tool("wire_funds", tool_requires_approval=True)
    assert dec_held.allowed is False
    assert dec_held.requires_approval is True

    # With pre-approval
    dec_approved = engine.evaluate_tool(
        "wire_funds", tool_requires_approval=True, is_pre_approved=True
    )
    assert dec_approved.allowed is True


def test_enforce_tool_raises_typed_errors() -> None:
    cfg = PolicyConfig(denied_tools={"blocked_tool"}, approval_required_tools={"sensitive_tool"})
    engine = PolicyEngine(cfg)

    with pytest.raises(PolicyViolationError):
        engine.enforce_tool("blocked_tool")

    with pytest.raises(ApprovalRequiredError):
        engine.enforce_tool("sensitive_tool")
