"""Unit tests for tool definition, registration, and argument validation."""

import pytest
from modelsentinel.errors import (
    ToolArgumentError,
    ToolExecutionError,
    ToolNotFoundError,
)
from modelsentinel.tools import ToolDefinition, ToolRegistry


def test_tool_definition_validation() -> None:
    defn = ToolDefinition(
        name="calculate_sum",
        description="Add two numbers",
        input_schema={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    )
    assert defn.name == "calculate_sum"


def test_tool_registry_rejects_duplicates() -> None:
    reg = ToolRegistry()
    reg.register_tool("ping", "Ping service", lambda: "pong")
    with pytest.raises(ValueError, match="already registered"):
        reg.register_tool("ping", "Ping duplicate", lambda: "pong")


def test_tool_registry_rejects_non_callable() -> None:
    reg = ToolRegistry()
    defn = ToolDefinition(name="bad_tool", description="no handler")
    with pytest.raises(TypeError, match="must be callable"):
        reg.register(defn, handler="not_a_function")  # type: ignore


def test_tool_argument_validation() -> None:
    reg = ToolRegistry()
    reg.register_tool(
        name="set_user_age",
        description="Set age",
        handler=lambda username, age: f"{username}:{age}",
        input_schema={
            "type": "object",
            "properties": {"username": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["username", "age"],
        },
    )

    item = reg.get("set_user_age")

    # Valid execution
    res = item.execute({"username": "alice", "age": 28})
    assert res == "alice:28"

    # Missing required argument
    with pytest.raises(ToolArgumentError, match="missing required argument"):
        item.execute({"username": "alice"})

    # Wrong type for argument (bool passed for int)
    with pytest.raises(ToolArgumentError, match="expected integer, got bool"):
        item.execute({"username": "alice", "age": True})


def test_tool_execution_error_wrapping() -> None:
    def buggy_handler() -> None:
        raise ZeroDivisionError("division by zero in tool")

    reg = ToolRegistry()
    reg.register_tool("buggy", "Throws error", buggy_handler)

    with pytest.raises(ToolExecutionError, match="failed during execution"):
        reg.get("buggy").execute({})


def test_tool_nested_and_constraint_validation() -> None:
    reg = ToolRegistry()
    reg.register_tool(
        name="create_alert",
        description="Create alert",
        handler=lambda severity, tags, meta: {"severity": severity, "tags": tags, "meta": meta},
        input_schema={
            "type": "object",
            "properties": {
                "severity": {"type": "string", "enum": ["LOW", "HIGH"]},
                "tags": {"type": "array", "items": {"type": "string", "minLength": 2}},
                "meta": {
                    "type": "object",
                    "properties": {"count": {"type": "integer", "minimum": 1, "maximum": 10}},
                    "required": ["count"],
                    "additionalProperties": False,
                },
            },
            "required": ["severity", "tags", "meta"],
            "additionalProperties": False,
        },
    )

    item = reg.get("create_alert")
    assert item.execute({"severity": "HIGH", "tags": ["sec"], "meta": {"count": 5}})["severity"] == "HIGH"

    with pytest.raises(ToolArgumentError, match="must be one of"):
        item.execute({"severity": "CRITICAL", "tags": ["sec"], "meta": {"count": 5}})

    with pytest.raises(ToolArgumentError, match="length >= 2"):
        item.execute({"severity": "LOW", "tags": ["x"], "meta": {"count": 5}})

    with pytest.raises(ToolArgumentError, match="<= 10"):
        item.execute({"severity": "LOW", "tags": ["sec"], "meta": {"count": 99}})

    with pytest.raises(ToolArgumentError, match="unexpected field"):
        item.execute({"severity": "LOW", "tags": ["sec"], "meta": {"count": 5, "extra": 1}})
