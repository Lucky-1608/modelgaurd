"""ModelSentinel Benchmark Runner.

Executes the reproducible benchmark suite comparing Baseline vs Guarded
reliability metrics against either a live LLM or standard test suite.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from modelsentinel import EvaluationRunner, OpenAIAdapter, get_standard_benchmark_suite

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def main():
    print("Executing ModelSentinel benchmark suite...\n")
    suite = get_standard_benchmark_suite()
    runner = EvaluationRunner(max_retries=1)

    live_gen = None
    if os.getenv("BENCHMARK_LIVE"):
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            live_gen = OpenAIAdapter(api_key=api_key, model="gpt-4o-mini")
            print("Benchmarking live provider: OpenAI gpt-4o-mini\n")
        else:
            base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
            live_gen = OpenAIAdapter(api_key="ollama", base_url=base_url, model="llama3.2")
            print(f"Benchmarking live provider: Local Ollama at {base_url}\n")

    report = runner.run(suite, live_generator=live_gen)
    print(report.summary_markdown())
    print("\nCase Details:")
    for c in report.results_by_case:
        status_b = "VALID" if c["baseline_success"] else "FAIL "
        status_g = "VALID" if c["guarded_success"] else "FAIL "
        rec = "RECOVERED" if c["recovered"] else "         "
        print(f"[{c['case_id']}] {c['name']:<40} | Base: {status_b} | Guard: {status_g} | {rec}")


if __name__ == "__main__":
    main()
