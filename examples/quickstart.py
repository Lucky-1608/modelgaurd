"""ModelSentinel Quickstart Example.

Demonstrates validating structured outputs using Pydantic and ModelSentinel's
guarded_generate interface without requiring an API key.
"""

from typing import Literal
from pydantic import BaseModel, Field

from modelsentinel import MockGenerator, guarded_generate


# Step 1: Define your target schema using standard Pydantic v2
class UserProfile(BaseModel):
    name: str = Field(..., description="User full name", min_length=1)
    age: int = Field(..., description="User age in years", ge=18, le=120)
    email: str = Field(..., description="Corporate email address")
    role: Literal["admin", "member", "guest"] = "member"


def main():
    # Step 2: Set up a generator (using MockGenerator for zero-cost offline demonstration)
    mock_model = MockGenerator(responses=[
        '{"name": "Alice Cooper", "age": 29, "email": "alice@acme.com", "role": "admin"}'
    ])

    print("Running guarded generation...")
    result = guarded_generate(
        prompt="Extract user details for Alice Cooper, age 29, admin at acme.com",
        schema=UserProfile,
        generator=mock_model,
        max_retries=1,
    )

    print(f"\nStatus: {'SUCCESS' if result.success else 'FAILED'}")
    print(f"Attempts: {result.attempts}")
    print(f"Latency: {result.elapsed_time:.4f}s")
    if result.success and result.data:
        print(f"Validated User: {result.data.name} ({result.data.role}), Age: {result.data.age}")
        print(f"Raw Dump: {result.data.model_dump()}")


if __name__ == "__main__":
    main()
