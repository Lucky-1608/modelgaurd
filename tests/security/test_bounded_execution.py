"""Security tests for bounded execution limits and secret protection."""

from pydantic import BaseModel
from modelsentinel import (
    MockAdapter,
    ModelSentinelRuntime,
    RuntimeConfig,
    ToolRegistry,
)


class DataModel(BaseModel):
    value: int


def test_retry_limits_strictly_enforced() -> None:
    """Max retries strictly limits the number of model invocations."""
    # Provide 10 malformed responses
    responses = [f'{{"value": "bad_{i}"}}' for i in range(10)]
    adapter = MockAdapter(responses)

    # Allow exactly 1 retry (max 2 attempts total)
    config = RuntimeConfig(max_retries=1)
    runtime = ModelSentinelRuntime(adapter=adapter, config=config)

    result = runtime.execute("Get value", schema=DataModel)
    assert result.success is False
    assert result.attempts == 2
    assert adapter.call_count == 2  # Proves strict bounding!


def test_output_size_bound_enforced() -> None:
    """Oversized outputs exceeding configured max_output_bytes are rejected."""
    huge_output = '{"value": 1, "padding": "' + ("A" * 2000) + '"}'
    adapter = MockAdapter([huge_output])

    # Restrict to 1000 bytes
    config = RuntimeConfig(max_output_bytes=1000)
    runtime = ModelSentinelRuntime(adapter=adapter, config=config)

    result = runtime.execute("Get value", schema=DataModel)
    assert result.success is False
    assert result.error_type == "ExecutionBudgetExceededError"


def test_tool_call_count_bound_enforced() -> None:
    """Tool calls are bounded by max_tool_calls to prevent denial-of-service loops."""
    tools = ToolRegistry()
    tools.register_tool("ping", "Ping", lambda: "pong")

    adapter = MockAdapter(['{"action": "tool_call", "tool": "ping", "arguments": {}}'])
    config = RuntimeConfig(max_tool_calls=0)  # Budget of 0 calls allowed
    runtime = ModelSentinelRuntime(adapter=adapter, config=config, tools=tools)

    result = runtime.execute("Ping")
    assert result.success is False
    assert result.tool_calls[0].executed is False
    assert "Exceeded max tool calls limit" in result.tool_calls[0].decision.reason


def test_secrets_redacted_in_runtime_traces() -> None:
    """API keys and secrets present in raw prompts or responses are scrubbed from execution trace."""
    adapter = MockAdapter(['{"status": "ok", "leaked_secret": "sk-1234567890abcdef12345678"}'])
    config = RuntimeConfig(redact_secrets=True)
    runtime = ModelSentinelRuntime(adapter=adapter, config=config)

    result = runtime.execute("Prompt with secret sk-999988887777666655554444")
    assert result.trace is not None
    trace_json = result.trace.export_json()

    assert "sk-1234567890abcdef12345678" not in trace_json
    assert "sk-999988887777666655554444" not in trace_json
    assert "sk-[REDACTED]" in trace_json


def test_timeout_seconds_bound_enforced() -> None:
    """Execution exceeding timeout_seconds aborts with ExecutionBudgetExceededError."""
    import time

    def slow_call(_messages: list[dict[str, str]]) -> str:
        time.sleep(0.05)
        return '{"value": "bad"}'

    adapter = MockAdapter([slow_call, '{"value": 1}'])
    config = RuntimeConfig(max_retries=2, timeout_seconds=0.02)
    runtime = ModelSentinelRuntime(adapter=adapter, config=config)

    result = runtime.execute("Get value", schema=DataModel)
    assert result.success is False
    assert result.error_type == "ExecutionBudgetExceededError"
    assert adapter.call_count == 1
