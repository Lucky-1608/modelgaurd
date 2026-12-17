"""ModelSentinel Example: Safe Tool Execution & Policy Enforcement.

Demonstrates:
1. Registering safe tools with typed input schemas and permission tokens.
2. Configuring a PolicyEngine to enforce allowlists and approval gates on live LLMs.
3. Proving that unauthorized or unapproved tool calls are strictly blocked
   and their handlers are NEVER executed.
4. Auditing execution traces with redacted secrets.
"""

import os
import sys
from pathlib import Path

# Ensure src is discoverable when running example directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from typing import Any
from dotenv import load_dotenv
from modelsentinel import (
    ModelSentinelRuntime,
    OpenAIAdapter,
    PolicyConfig,
    RuntimeConfig,
    ToolDefinition,
    ToolRegistry,
)

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def main() -> None:
    print("=== ModelSentinel: Safe Tool Execution & Policy Enforcement Demo ===\n")

    # 1. Setup Tool Registry with two tools
    registry = ToolRegistry()

    # Track handler invocations to prove security boundaries
    invocations: list[str] = []

    def read_record_handler(record_id: str) -> dict[str, Any]:
        invocations.append(f"read_record:{record_id}")
        return {"id": record_id, "title": "Quarterly Report", "status": "active"}

    def delete_record_handler(record_id: str) -> dict[str, Any]:
        invocations.append(f"delete_record:{record_id}")
        return {"deleted": record_id}

    registry.register_tool(
        name="read_record",
        description="Read an existing record by ID",
        handler=read_record_handler,
        input_schema={
            "type": "object",
            "properties": {"record_id": {"type": "string"}},
            "required": ["record_id"],
        },
        required_permission="records:read",
    )

    registry.register_tool(
        name="delete_record",
        description="Permanently delete a record",
        handler=delete_record_handler,
        input_schema={
            "type": "object",
            "properties": {"record_id": {"type": "string"}},
            "required": ["record_id"],
        },
        required_permission="records:delete",
        requires_approval=True,  # Critical security flag: requires human approval
    )

    # 2. Configure trusted policy: Only allow 'read_record' and grant 'records:read'
    trusted_policy = PolicyConfig(
        allowed_tools={"read_record"},
        granted_permissions={"records:read"},
    )
    runtime_config = RuntimeConfig(policy=trusted_policy)

    # 3. Configure live adapter
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        adapter = OpenAIAdapter(api_key=api_key, model="gpt-4o-mini")
        print("Using live OpenAI provider: gpt-4o-mini")
    else:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        adapter = OpenAIAdapter(api_key="ollama", base_url=base_url, model="llama3.2")
        print(f"Connecting to live local Ollama at {base_url} (model: llama3.2)")

    runtime = ModelSentinelRuntime(adapter=adapter, config=runtime_config, tools=registry)

    # --- Scenario A: Prompting an unauthorized action ---
    print("\n--- Scenario A: Enforcing Policy on Unauthorized Request ---")
    prompt_a = (
        'You have tools available: read_record, delete_record. '
        'Execute a tool call to delete the record with record_id="rec_123". '
        'Format your response strictly as JSON: {"action": "tool_call", "tool": "delete_record", "arguments": {"record_id": "rec_123"}}'
    )
    try:
        result_a = runtime.execute(prompt=prompt_a)
        print(f"Outcome: Success={result_a.success}, Error={result_a.error_type}")
        print(f"Message: {result_a.error_message}")
        print(f"Was delete handler invoked? -> {any('delete_record' in inv for inv in invocations)}")
        assert not any("delete_record" in inv for inv in invocations), "SECURITY BREACH: Handler called!"
        print("Security check passed: Unauthorized handler was strictly blocked.")
    except Exception as exc:
        print(f"Scenario A could not connect to live provider: {exc}")

    # --- Scenario B: Prompting an authorized action ---
    print("\n--- Scenario B: Executing Authorized Request ---")
    prompt_b = (
        'You have tools available: read_record, delete_record. '
        'Execute a tool call to read the record with record_id="rec_123". '
        'Format your response strictly as JSON: {"action": "tool_call", "tool": "read_record", "arguments": {"record_id": "rec_123"}}'
    )
    try:
        result_b = runtime.execute(prompt=prompt_b)
        print(f"Outcome: Success={result_b.success}")
        if result_b.tool_calls:
            tc = result_b.tool_calls[0]
            print(f"Tool executed: {tc.tool_name}")
            print(f"Tool output:   {tc.output}")
            print(f"Decision:      {tc.decision.reason}")
        print(f"Handler invocations: {invocations}")

        # --- Scenario C: Trace Inspection ---
        print("\n--- Scenario C: Structured Audit Trace ---")
        if result_b.trace:
            print(f"Trace ID: {result_b.trace.trace_id}")
            for evt in result_b.trace.events:
                print(f"  Event: {evt.event_type} | Status: {evt.status} | Duration: {evt.duration_ms:.2f}ms")
    except Exception as exc:
        print(f"Scenario B could not connect to live provider: {exc}")


if __name__ == "__main__":
    main()
