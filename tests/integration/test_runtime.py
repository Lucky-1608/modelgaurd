"""Integration tests for ModelSentinel runtime orchestration."""

from pydantic import BaseModel
from modelsentinel import (
    AuthenticationError,
    MockAdapter,
    ModelSentinelRuntime,
    PolicyConfig,
    RuntimeConfig,
    ToolRegistry,
)


class CityInfo(BaseModel):
    city: str
    population: int


def test_runtime_schema_success_first_attempt() -> None:
    adapter = MockAdapter(['{"city": "Tokyo", "population": 14000000}'])
    runtime = ModelSentinelRuntime(adapter=adapter)

    result = runtime.execute(prompt="Get Tokyo info", schema=CityInfo)
    assert result.success is True
    assert result.attempts == 1
    assert result.recovered is False
    assert result.data is not None
    assert result.data.city == "Tokyo"
    assert result.data.population == 14000000
    assert result.trace is not None
    assert len(result.trace.events) >= 2


def test_runtime_schema_recovery_on_retry() -> None:
    # First response has string for population, second response fixes it
    adapter = MockAdapter([
        '{"city": "Paris", "population": "two million"}',
        '{"city": "Paris", "population": 2161000}',
    ])
    config = RuntimeConfig(max_retries=1)
    runtime = ModelSentinelRuntime(adapter=adapter, config=config)

    result = runtime.execute(prompt="Get Paris info", schema=CityInfo)
    assert result.success is True
    assert result.attempts == 2
    assert result.recovered is True
    assert result.data is not None
    assert result.data.population == 2161000


def test_runtime_exhausted_retries_fails_cleanly() -> None:
    adapter = MockAdapter([
        '{"city": "London", "population": "unknown"}',
        '{"city": "London", "population": "still unknown"}',
    ])
    config = RuntimeConfig(max_retries=1)
    runtime = ModelSentinelRuntime(adapter=adapter, config=config)

    result = runtime.execute(prompt="Get London info", schema=CityInfo)
    assert result.success is False
    assert result.attempts == 2
    assert result.recovered is False
    assert result.data is None
    assert result.error_type == "SchemaValidationError"
    assert len(result.diagnostics) >= 1


def test_runtime_authentication_error_never_retries() -> None:
    adapter = MockAdapter([
        AuthenticationError("Invalid API key"),
        '{"city": "Berlin", "population": 3600000}',
    ])
    config = RuntimeConfig(max_retries=2)
    runtime = ModelSentinelRuntime(adapter=adapter, config=config)

    result = runtime.execute(prompt="Get Berlin info", schema=CityInfo)
    assert result.success is False
    assert result.attempts == 1  # Did NOT retry!
    assert result.error_type == "AuthenticationError"


def test_runtime_authorized_tool_execution() -> None:
    invoked = []
    def calc_tool(val: int) -> int:
        invoked.append(val)
        return val * 2

    tools = ToolRegistry()
    tools.register_tool(
        name="calc",
        description="Double",
        handler=calc_tool,
        input_schema={"type": "object", "properties": {"val": {"type": "integer"}}, "required": ["val"]},
    )

    adapter = MockAdapter(['{"action": "tool_call", "tool": "calc", "arguments": {"val": 21}}'])
    runtime = ModelSentinelRuntime(adapter=adapter, tools=tools)

    result = runtime.execute(prompt="Double 21")
    assert result.success is True
    assert invoked == [21]
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].output == 42


def test_runtime_tool_execution_failure_sets_error_fields() -> None:
    def failing_tool() -> None:
        raise RuntimeError("boom")

    tools = ToolRegistry()
    tools.register_tool("fail_tool", "Fails", failing_tool)
    adapter = MockAdapter(['{"action": "tool_call", "tool": "fail_tool", "arguments": {}}'])
    runtime = ModelSentinelRuntime(adapter=adapter, tools=tools)

    result = runtime.execute(prompt="Run fail_tool")
    assert result.success is False
    assert result.error_type == "ToolExecutionError"
    assert result.error_message is not None and "boom" in result.error_message


def test_runtime_tool_then_schema_multiturn() -> None:
    tools = ToolRegistry()
    tools.register_tool(
        name="lookup_pop",
        description="Lookup population",
        handler=lambda city: {"city": city, "population": 14000000},
        input_schema={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    )
    adapter = MockAdapter([
        '{"action": "tool_call", "tool": "lookup_pop", "arguments": {"city": "Tokyo"}}',
        '{"city": "Tokyo", "population": 14000000}',
    ])
    runtime = ModelSentinelRuntime(
        adapter=adapter,
        config=RuntimeConfig(max_retries=0),
        tools=tools,
    )

    result = runtime.execute(prompt="Get Tokyo info", schema=CityInfo)
    assert result.success is True
    assert result.recovered is False
    assert result.attempts == 2
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].executed is True
    assert result.data is not None
    assert result.data.city == "Tokyo"


def test_runtime_async_execute() -> None:
    import asyncio

    adapter = MockAdapter([
        '{"city": "Osaka", "population": "bad"}',
        '{"city": "Osaka", "population": 2750000}',
    ])
    runtime = ModelSentinelRuntime(adapter=adapter, config=RuntimeConfig(max_retries=1))

    result = asyncio.run(runtime.async_execute(prompt="Get Osaka info", schema=CityInfo))
    assert result.success is True
    assert result.recovered is True
    assert result.attempts == 2
    assert result.data is not None
    assert result.data.population == 2750000
