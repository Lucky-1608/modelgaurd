"""ModelSentinel with Google Gemma (Open-Weight AI Model).

Demonstrates guarding open-weight Gemma models (e.g. Gemma 2 via Ollama,
vLLM, or Google Gemini API OpenAI compatibility endpoint).
"""

import os
from typing import List, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from modelsentinel import MockGenerator, OpenAIAdapter, guarded_generate

load_dotenv()


# Target Schema: Security Code Audit
class SecurityAuditReport(BaseModel):
    repository_name: str
    vulnerabilities_detected: int = Field(..., ge=0)
    highest_severity: Literal["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
    recommendations: List[str] = Field(..., min_length=1)
    passed_audit: bool


def main():
    print("=" * 60)
    print("ModelSentinel: Guarding Open-Weight Gemma Models")
    print("=" * 60)

    prompt = (
        "Perform a security audit for repo 'payment-gateway-service'. "
        "Found 2 medium vulnerabilities in dependency versions. "
        "Recommend upgrading cryptography library and enabling secret scanning. "
        "Audit did not pass."
    )

    # 1. Check if live endpoint or Ollama is available
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")

    generator = None

    if os.getenv("USE_LIVE_GEMMA") and gemini_key:
        print("[Mode] Using Google Gemini API (Gemma endpoint)")
        generator = OpenAIAdapter(
            api_key=gemini_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            model=os.getenv("GEMMA_MODEL", "gemma-2-9b-it"),
        )
    elif os.getenv("USE_OLLAMA_GEMMA"):
        print(f"[Mode] Using Local Ollama Gemma at {ollama_url}")
        generator = OpenAIAdapter(
            api_key="ollama",
            base_url=ollama_url,
            model="gemma2",
        )
    else:
        print("[Mode] Using Deterministic Offline Simulation of Gemma Model")
        # Simulates Gemma response on Attempt 1 (fenced markdown with string count)
        # and successful repair on Attempt 2
        gemma_attempt_1 = """```json
{
  "repository_name": "payment-gateway-service",
  "vulnerabilities_detected": "two",
  "highest_severity": "MEDIUM",
  "recommendations": ["Upgrade cryptography library", "Enable secret scanning"],
  "passed_audit": false
}
```"""
        gemma_attempt_2 = """{
  "repository_name": "payment-gateway-service",
  "vulnerabilities_detected": 2,
  "highest_severity": "MEDIUM",
  "recommendations": ["Upgrade cryptography library", "Enable secret scanning"],
  "passed_audit": false
}"""
        generator = MockGenerator(responses=[gemma_attempt_1, gemma_attempt_2])

    result = guarded_generate(
        prompt=prompt,
        schema=SecurityAuditReport,
        generator=generator,
        max_retries=1,
    )

    print(f"\nResult: {result.summary()}")
    print(f"Attempts: {result.attempts}")
    print(f"Recovered on retry: {result.recovered}")

    if result.success and result.data:
        print("\nValidated Pydantic Data:")
        print(result.data.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
