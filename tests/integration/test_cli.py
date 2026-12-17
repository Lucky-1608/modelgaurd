"""Integration tests for ModelSentinel CLI commands."""

import json
from pathlib import Path
import pytest
from modelsentinel.cli import main


def test_cli_version_flag(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "ModelSentinel 0.1.0" in captured.out


def test_cli_run_benchmark(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    # Create temporary dataset
    data_file = tmp_path / "test_cases.jsonl"
    data_file.write_text(
        '{"id": "c1", "category": "tool_authorization", "input": {"tool_name": "t1"}, "policy": {"allowed_tools": ["t1"]}, "expected": {"decision": "allow", "handler_invoked": true}}\n',
        encoding="utf-8",
    )
    report_file = tmp_path / "out_report.json"

    ret = main(["run-benchmark", "--dataset", str(data_file), "--output", str(report_file)])
    assert ret == 0
    assert report_file.is_file()

    captured = capsys.readouterr()
    assert "Task Success" in captured.out
    assert "100.0%" in captured.out


def test_cli_compare_reports(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    rep_a = tmp_path / "rep_a.json"
    rep_b = tmp_path / "rep_b.json"

    base_data = {
        "report_id": "r1",
        "timestamp": 1000.0,
        "dataset_version": "v1",
        "model_identifier": "mock",
        "metrics": {"total_cases": 1, "passed_cases": 1, "failed_cases": 0, "unauthorized_executions_count": 0},
        "results": [{"case_id": "c1", "category": "gen", "passed": True, "expected": {}, "actual": {}, "latency_ms": 1.0}],
    }
    rep_a.write_text(json.dumps(base_data), encoding="utf-8")
    rep_b.write_text(json.dumps(base_data), encoding="utf-8")

    ret = main(["compare", "--baseline", str(rep_a), "--current", str(rep_b)])
    assert ret == 0
    captured = capsys.readouterr()
    assert "NO REGRESSIONS DETECTED" in captured.out


def test_cli_inspect_trace(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    trace_file = tmp_path / "sample_trace.json"
    trace_data = {
        "trace_id": "tr_12345",
        "total_duration_ms": 15.2,
        "event_count": 1,
        "events": [
            {
                "event_id": "evt_001",
                "event_type": "model_call",
                "timestamp": 1000.0,
                "duration_ms": 10.0,
                "status": "success",
                "details": {"tokens": 20},
            }
        ],
    }
    trace_file.write_text(json.dumps(trace_data), encoding="utf-8")

    ret = main(["inspect-trace", "--trace", str(trace_file)])
    assert ret == 0
    captured = capsys.readouterr()
    assert "Trace ID: tr_12345" in captured.out
    assert "model_call" in captured.out
