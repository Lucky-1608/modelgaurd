"""ModelSentinel CLI Benchmark Runner.

Executes the standard reproducible benchmark suite comparing Baseline vs Guarded
reliability metrics.
"""

from modelsentinel import EvaluationRunner, get_standard_benchmark_suite


def main():
    print("Executing ModelSentinel reproducible benchmark suite...\n")
    suite = get_standard_benchmark_suite()
    runner = EvaluationRunner(max_retries=1)

    report = runner.run(suite)

    print(report.summary_markdown())
    print("\nCase Details:")
    for c in report.results_by_case:
        status_b = "VALID" if c["baseline_success"] else "FAIL "
        status_g = "VALID" if c["guarded_success"] else "FAIL "
        rec = "RECOVERED" if c["recovered"] else "         "
        print(f"[{c['case_id']}] {c['name']:<40} | Base: {status_b} | Guard: {status_g} | {rec}")


if __name__ == "__main__":
    main()
