"""ModelSentinel Bounded Recovery Demonstration.

Demonstrates how ModelSentinel catches schema validation failures on live models,
formats precise diagnostic feedback, and guides the model to recover valid data
within a strictly bounded retry budget.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from modelsentinel import OpenAIAdapter, guarded_generate

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class ServerMetric(BaseModel):
    hostname: str = Field(..., description="Canonical hostname e.g. srv-prod-01")
    cpu_percent: float = Field(..., ge=0.0, le=100.0, description="CPU usage percent between 0.0 and 100.0")
    memory_mb: int = Field(..., gt=0, description="Allocated memory in MB (integer)")
    status: str = Field(..., pattern=r"^(OK|WARNING|CRITICAL)$", description="Must be exactly OK, WARNING, or CRITICAL")


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        adapter = OpenAIAdapter(api_key=api_key, model="gpt-4o-mini")
        print("Using live OpenAI provider: gpt-4o-mini")
    else:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        adapter = OpenAIAdapter(api_key="ollama", base_url=base_url, model="llama3.2")
        print(f"Connecting to live local Ollama at {base_url} (model: llama3.2)")

    print("\nRunning guarded generation with bounded recovery (max_retries=2)...")
    prompt = (
        "Server status: srv-prod-01 is currently under heavy load at 94.5% CPU, "
        "using 16384 MB memory. The operational state is CRITICAL. "
        "Extract these metrics into the target schema."
    )

    try:
        result = guarded_generate(
            prompt=prompt,
            schema=ServerMetric,
            generator=adapter,
            max_retries=2,
        )

        print(f"\nResult: {result.summary()}")
        print(f"Recovered on Retry: {result.recovered}")
        print(f"Total Attempts: {result.attempts}")

        print("\nAttempt Breakdown:")
        for att in result.history:
            print(f"  Attempt {att.attempt_number}: Success={att.success} ({att.duration_seconds:.4f}s)")
            if not att.success:
                print(f"    Diagnostics raised: {[d.message for d in att.diagnostics]}")

        if result.success and result.data:
            print(f"\nFinal Validated Data:\n{result.data.model_dump_json(indent=2)}")
        else:
            print(f"\nValidation failed: {result.error_type} - {result.error_message}")
    except Exception as exc:
        print(f"\nCould not connect to live provider: {exc}")
        print("Hint: Start Ollama locally with `ollama run llama3.2` or set OPENAI_API_KEY in your .env file.")


if __name__ == "__main__":
    main()
