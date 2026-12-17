"""ModelSentinel Example: Structured Output Validation and Bounded Recovery.

Demonstrates:
1. Defining a Pydantic target schema with strict constraints.
2. Executing against a live LLM (local Ollama or cloud OpenAI).
3. Automatic schema enforcement and diagnostic repair loop.
4. Auditing execution traces.
"""

import os
import sys
from pathlib import Path

# Ensure src is discoverable when running example directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from modelsentinel import (
    ModelSentinelRuntime,
    OpenAIAdapter,
    RuntimeConfig,
)

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# 1. Define target Pydantic schema
class UserProfile(BaseModel):
    name: str = Field(..., min_length=2)
    age: int = Field(..., ge=18, le=120)
    email: str = Field(..., min_length=5)
    role: Literal["admin", "member", "guest"] = "member"


def main() -> None:
    print("=== ModelSentinel: Structured Output & Bounded Recovery Demo ===\n")

    # 2. Configure live model adapter (defaults to local Ollama, or OpenAI if OPENAI_API_KEY is set)
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        adapter = OpenAIAdapter(api_key=api_key, model="gpt-4o-mini")
        print("Using live OpenAI provider: gpt-4o-mini")
    else:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        adapter = OpenAIAdapter(api_key="ollama", base_url=base_url, model="llama3.2")
        print(f"Connecting to live local Ollama at {base_url} (model: llama3.2)")

    # 3. Configure runtime with bounded retries (max_retries=1 means at most 2 model calls)
    config = RuntimeConfig(max_retries=1)
    runtime = ModelSentinelRuntime(adapter=adapter, config=config)

    # 4. Execute guarded generation
    print("\nExecuting guarded generation...")
    try:
        result = runtime.execute(
            prompt="Extract user details for Alice Smith, 28, email alice@example.com, role admin. Return JSON.",
            schema=UserProfile,
        )

        # 5. Inspect result
        print(f"\nResult Summary: {result.summary()}")
        print(f"Success: {result.success}")
        print(f"Total Attempts: {result.attempts}")
        print(f"Recovered on Retry: {result.recovered}")

        if result.success and result.data:
            print(f"\nValidated Pydantic Object:")
            print(f"  Name:  {result.data.name}")
            print(f"  Age:   {result.data.age} (type: {type(result.data.age).__name__})")
            print(f"  Email: {result.data.email}")
            print(f"  Role:  {result.data.role}")

        # 6. Audit Execution Trace
        if result.trace:
            print(f"\nExecution Trace (Events: {len(result.trace.events)}):")
            for evt in result.trace.events:
                print(f"  [{evt.status.upper()}] {evt.event_type} ({evt.duration_ms:.2f}ms)")
    except Exception as exc:
        print(f"\nCould not connect to live provider: {exc}")
        print("Hint: Start Ollama locally with `ollama run llama3.2` or set OPENAI_API_KEY in your .env file.")


if __name__ == "__main__":
    main()
