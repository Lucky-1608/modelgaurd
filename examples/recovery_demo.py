"""ModelSentinel Bounded Recovery Demonstration.

Demonstrates how ModelSentinel catches schema validation failures, formats
precise diagnostic feedback, and guides the model to recover valid data.
"""

from pydantic import BaseModel, Field
from modelsentinel import MockGenerator, guarded_generate


class ServerMetric(BaseModel):
    hostname: str
    cpu_percent: float = Field(..., ge=0.0, le=100.0)
    memory_mb: int = Field(..., gt=0)
    status: str = Field(..., pattern=r"^(OK|WARNING|CRITICAL)$")


def main():
    # Attempt 1: Has string for cpu_percent and lowercase status
    attempt_1 = '{"hostname": "srv-prod-01", "cpu_percent": "ninety-two", "memory_mb": 16384, "status": "critical"}'
    # Attempt 2: Model corrects the issues based on ModelSentinel feedback
    attempt_2 = '{"hostname": "srv-prod-01", "cpu_percent": 92.0, "memory_mb": 16384, "status": "CRITICAL"}'

    model = MockGenerator(responses=[attempt_1, attempt_2])

    print("Running guarded generation with bounded recovery (max_retries=1)...")
    result = guarded_generate(
        prompt="Parse metrics for server srv-prod-01",
        schema=ServerMetric,
        generator=model,
        max_retries=1,
    )

    print(f"\nResult: {result.summary()}")
    print(f"Recovered: {result.recovered}")
    print(f"Total Attempts: {result.attempts}")

    print("\nAttempt Breakdown:")
    for att in result.history:
        print(f"  Attempt {att.attempt_number}: Success={att.success} ({att.duration_seconds:.4f}s)")
        if not att.success:
            print(f"    Diagnostics raised: {[d.message for d in att.diagnostics]}")

    if result.success and result.data:
        print(f"\nFinal Validated Data:\n{result.data.model_dump_json(indent=2)}")


if __name__ == "__main__":
    main()
