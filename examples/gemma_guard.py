"""ModelSentinel with Google Gemma (Open-Weight AI Model).

Demonstrates guarding open-weight Gemma models (e.g. Gemma 2 via Ollama,
vLLM, or Google Gemini API OpenAI compatibility endpoint).
"""

import os
from pathlib import Path
from typing import List, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from modelsentinel import OpenAIAdapter, guarded_generate

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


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
        "Audit did not pass. Respond strictly in valid JSON."
    )

    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY")
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")

    if gemini_key:
        print("[Mode] Using Google Gemini API (Gemma endpoint)")
        generator = OpenAIAdapter(
            api_key=gemini_key,
            base_url=os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
            model=os.getenv("GEMMA_MODEL", "gemini-2.0-flash"),
        )
    else:
        print(f"[Mode] Connecting to local Ollama Gemma instance at {ollama_url}")
        generator = OpenAIAdapter(
            api_key="ollama",
            base_url=ollama_url,
            model=os.getenv("GEMMA_MODEL", "gemma2"),
        )

    try:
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
        else:
            print(f"Failed: {result.error_type} - {result.error_message}")
    except Exception as exc:
        print(f"\nCould not connect to Gemma endpoint: {exc}")
        print("Hint: Run `ollama run gemma2` or set GEMINI_API_KEY in your .env file.")


if __name__ == "__main__":
    main()
