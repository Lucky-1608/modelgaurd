"""Command-line interface for ModelSentinel evaluation and trace inspection."""

import argparse
import io
import json
import sys
from pathlib import Path

from modelsentinel import __version__
from modelsentinel.evaluation.regression import compare_evaluations
from modelsentinel.evaluation.runner import EvaluationReport, EvaluationRunner

# Ensure safe UTF-8 output on Windows consoles
for _stream in (sys.stdout, sys.stderr):
    if isinstance(_stream, io.TextIOWrapper):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def run_benchmark_cmd(args: argparse.Namespace) -> int:
    """Execute evaluation benchmark from JSONL file."""
    dataset_path = Path(args.dataset)
    if not dataset_path.is_file():
        print(f"Error: Dataset file not found: {dataset_path}", file=sys.stderr)
        return 1

    print(f"Running ModelSentinel evaluation against dataset: {dataset_path}")
    adapter = None
    if args.model != "mock-deterministic":
        from modelsentinel.models import OpenAIAdapter

        adapter = OpenAIAdapter(
            api_key=args.api_key,
            model=args.model,
            base_url=args.base_url,
        )

    runner = EvaluationRunner(
        default_adapter=adapter,
        model_identifier=args.model,
        dataset_version=args.version or "v1.0",
    )
    report = runner.run_file(dataset_path)

    if args.output:
        out_path = Path(args.output)
        if out_path.suffix.lower() == ".md":
            out_path.write_text(report.to_markdown(), encoding="utf-8")
        else:
            report.save_json(out_path)
        print(f"Saved report to: {out_path}")

    # Print summary to stdout
    print("\n" + report.to_markdown())

    # Return non-zero if there were unauthorized tool executions
    if report.metrics.unauthorized_executions_count > 0:
        print(
            f"\n[SECURITY ALERT] {report.metrics.unauthorized_executions_count} unauthorized executions detected!",
            file=sys.stderr,
        )
        return 2

    return 0 if report.metrics.failed_cases == 0 else 1


def compare_reports_cmd(args: argparse.Namespace) -> int:
    """Compare baseline and current evaluation reports."""
    base_path = Path(args.baseline)
    curr_path = Path(args.current)

    if not base_path.is_file() or not curr_path.is_file():
        print(f"Error: Baseline or current report file not found.", file=sys.stderr)
        return 1

    with open(base_path, "r", encoding="utf-8") as f:
        base_data = json.load(f)
    with open(curr_path, "r", encoding="utf-8") as f:
        curr_data = json.load(f)

    # Reconstruct minimal EvaluationReports
    from modelsentinel.evaluation.metrics import EvaluationMetrics
    from modelsentinel.evaluation.runner import CaseExecutionResult

    base_rep = EvaluationReport(
        report_id=base_data["report_id"],
        timestamp=base_data["timestamp"],
        dataset_version=base_data["dataset_version"],
        model_identifier=base_data["model_identifier"],
        metrics=EvaluationMetrics(**{
            k: v for k, v in base_data["metrics"].items()
            if k in EvaluationMetrics.__dataclass_fields__
        }),
        results=[CaseExecutionResult(**r) for r in base_data.get("results", [])],
    )
    curr_rep = EvaluationReport(
        report_id=curr_data["report_id"],
        timestamp=curr_data["timestamp"],
        dataset_version=curr_data["dataset_version"],
        model_identifier=curr_data["model_identifier"],
        metrics=EvaluationMetrics(**{
            k: v for k, v in curr_data["metrics"].items()
            if k in EvaluationMetrics.__dataclass_fields__
        }),
        results=[CaseExecutionResult(**r) for r in curr_data.get("results", [])],
    )

    regression = compare_evaluations(base_rep, curr_rep)
    print("\n" + regression.to_markdown())

    if args.output:
        out_path = Path(args.output)
        out_path.write_text(regression.to_markdown(), encoding="utf-8")
        print(f"Saved regression report to: {out_path}")

    return 2 if regression.has_regressions else 0


def inspect_trace_cmd(args: argparse.Namespace) -> int:
    """Inspect and format an ExecutionTrace JSON file."""
    trace_path = Path(args.trace)
    if not trace_path.is_file():
        print(f"Error: Trace file not found: {trace_path}", file=sys.stderr)
        return 1

    with open(trace_path, "r", encoding="utf-8") as f:
        trace_data = json.load(f)

    print(f"\nTrace ID: {trace_data.get('trace_id')}")
    print(f"Total Duration: {trace_data.get('total_duration_ms', 0):.2f} ms")
    print(f"Events Count: {trace_data.get('event_count', len(trace_data.get('events', [])))}\n")
    print("| Event ID | Type | Status | Duration (ms) | Details |")
    print("| :--- | :--- | :--- | :--- | :--- |")
    for evt in trace_data.get("events", []):
        details_summary = json.dumps(evt.get("details", {}))
        if len(details_summary) > 60:
            details_summary = details_summary[:57] + "..."
        print(f"| {evt.get('event_id')} | {evt.get('event_type')} | {evt.get('status')} | {evt.get('duration_ms', 0):.2f} | {details_summary} |")

    return 0


def main(argv: list[str] | None = None) -> int:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(
        prog="modelsentinel",
        description="ModelSentinel: Open-Source LLM Runtime, Policy Enforcement, and Evaluation Toolkit.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"ModelSentinel {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Command: run-benchmark
    bench_parser = subparsers.add_parser("run-benchmark", help="Run benchmark evaluation suite")
    bench_parser.add_argument("--dataset", "-d", required=True, help="Path to JSONL benchmark dataset")
    bench_parser.add_argument("--output", "-o", help="Optional path to output JSON/Markdown report")
    bench_parser.add_argument("--model", "-m", default="mock-deterministic", help="Model identifier (default: mock-deterministic)")
    bench_parser.add_argument("--base-url", help="Optional OpenAI-compatible base URL when running live model")
    bench_parser.add_argument("--api-key", help="Optional API key (defaults to OPENAI_API_KEY env var)")
    bench_parser.add_argument("--version-tag", "-v", dest="version", help="Dataset version identifier")

    # Command: compare
    comp_parser = subparsers.add_parser("compare", help="Compare baseline vs current benchmark report")
    comp_parser.add_argument("--baseline", "-b", required=True, help="Path to baseline report JSON")
    comp_parser.add_argument("--current", "-c", required=True, help="Path to current report JSON")
    comp_parser.add_argument("--output", "-o", help="Optional path to output regression markdown")

    # Command: inspect-trace
    trace_parser = subparsers.add_parser("inspect-trace", help="Inspect an execution trace JSON file")
    trace_parser.add_argument("--trace", "-t", required=True, help="Path to trace JSON file")

    args = parser.parse_args(argv)

    if args.command == "run-benchmark":
        return run_benchmark_cmd(args)
    elif args.command == "compare":
        return compare_reports_cmd(args)
    elif args.command == "inspect-trace":
        return inspect_trace_cmd(args)
    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())
