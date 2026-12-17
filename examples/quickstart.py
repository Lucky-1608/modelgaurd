"""ModelSentinel Quickstart Example.

Demonstrates validating structured outputs using Pydantic and ModelSentinel's
guarded_generate runtime with a live model (Ollama locally or OpenAI).
"""

import os
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from modelsentinel import OpenAIAdapter, guarded_generate

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# Step 1: Define your target schema using standard Pydantic v2
class UserProfile(BaseModel):
    name: str = Field(..., description="User full name", min_length=1)
    age: int = Field(..., description="User age in years", ge=18, le=120)
    email: str = Field(..., description="Corporate email address")
    role: Literal["admin", "member", "guest"] = "member"


def main():
    # Step 2: Configure live model adapter (defaults to local Ollama, or OpenAI if OPENAI_API_KEY is set)
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        adapter = OpenAIAdapter(api_key=api_key, model="gpt-4o-mini")
        print("Using OpenAI live model: gpt-4o-mini")
    else:
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        adapter = OpenAIAdapter(api_key="ollama", base_url=base_url, model="llama3.2")
        print(f"Connecting to local Ollama at {base_url} (model: llama3.2)")

    print("\nRunning guarded generation...")
    try:
        result = guarded_generate(
            prompt="Extract user details for Alice Cooper, age 29, email alice@acme.com, role admin. Respond strictly in valid JSON.",
            schema=UserProfile,
            generator=adapter,
            max_retries=1,
        )

        print(f"\nStatus: {'SUCCESS' if result.success else 'FAILED'}")
        print(f"Attempts: {result.attempts}")
        print(f"Latency: {result.elapsed_time:.4f}s")
        if result.success and result.data:
            print(f"Validated User: {result.data.name} ({result.data.role}), Age: {result.data.age}")
            print(f"Raw Dump: {result.data.model_dump()}")
        else:
            print(f"Failed with error: {result.error_type} - {result.error_message}")
    except Exception as exc:
        print(f"\nExecution failed to connect to live provider: {exc}")
        print("Hint: Start Ollama locally with `ollama run llama3.2` or set OPENAI_API_KEY in your .env file.")


if __name__ == "__main__":
    main()
