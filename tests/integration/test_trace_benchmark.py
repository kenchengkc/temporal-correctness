"""Exercise reverse-order replay with both recorded trace formats."""

import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks import trace


def test_mlflow_trace_matches_reversed_run(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    run = trace._generate(plain, 17, False)
    traces = trace._generate(tmp_path, 17, False, mlflow=True)
    assert traces.name == "traces.jsonl" and not (tmp_path / "run.jsonl").exists()
    with run.open() as runs, traces.open() as records:
        for number, line, record in zip(range(17, 0, -1), runs, records, strict=True):
            row = json.loads(line)
            obj = json.loads(record)
            (span,) = obj["data"]["spans"]
            attrs = {key: json.loads(value) for key, value in span["attributes"].items()}
            assert obj["info"]["state"] == "OK"
            assert attrs["mlflow.traceRequestId"] == obj["info"]["trace_id"]
            assert obj["info"]["trace_id"] == "tr-" + base64.b64decode(span["trace_id"]).hex()
            assert base64.b64decode(span["span_id"]) == number.to_bytes(8)
            assert span["name"] == "retrieve"
            assert span["status"]["code"] == "STATUS_CODE_OK"
            assert span["end_time_unix_nano"] - span["start_time_unix_nano"] == 1_000_000
            assert attrs["mlflow.spanType"] == "RETRIEVER"
            assert attrs["mlflow.spanInputs"] == {
                "query_id": row["id"],
                "cutoff": (number - 1) % 4,
            }
            assert attrs["mlflow.spanOutputs"] == [
                {
                    "id": hit["id"],
                    "metadata": {"revision": hit["revision"]},
                    "page_content": "",
                }
                for hit in row["hits"]
            ]


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="requires Unix RSS")
@pytest.mark.parametrize("clean", [False, True])
def test_trace_benchmark(tmp_path: Path, clean: bool) -> None:
    command = [
        sys.executable,
        "-m",
        "benchmarks.trace",
        "--directory",
        str(tmp_path),
        "--check-rows",
        "--queries",
        "17",
        "--batch-size",
        "5",
    ]
    if clean:
        command.append("--clean")
    reports = []
    for fmt in ("run", "mlflow"):
        args = command if fmt == "run" else [*command, "--mlflow"]
        output = subprocess.check_output(args, text=True, timeout=30)
        result = json.loads(output)
        assert result["trace_format"] == fmt
        assert result["checked_rows"] == 17
        assert result["cli_exit"] == (0 if clean else 1)
        reports.append(result)

    run, mlflow = reports
    assert run["summary"] == mlflow["summary"]
    assert mlflow["trace_bytes"] > run["trace_bytes"] > 0
    assert (
        mlflow["input_bytes"] - run["input_bytes"]
        == mlflow["trace_bytes"] - run["trace_bytes"]
    )
    assert mlflow["output_bytes"] > run["output_bytes"] > 0
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="requires Unix RSS")
@pytest.mark.parametrize(("n", "mlflow"), [(100, False), (1000, True)])
def test_rollout_detects_losses_hidden_by_equal_recall(
    tmp_path: Path, n: int, mlflow: bool
) -> None:
    command = [
        sys.executable,
        "-m",
        "benchmarks.rollout",
        "--directory",
        str(tmp_path),
        "--queries",
        str(n),
        "--batch-size",
        "31",
    ]
    order = ["baseline", "challenger", "compare"]
    if mlflow:
        command += ["--mlflow", "--compare-first", "--html-limit", "5"]
        order = ["compare", "baseline", "challenger"]
    result = json.loads(subprocess.check_output(command, text=True, timeout=30))
    assert result["order"] == order
    assert result["trace_format"] == ("mlflow" if mlflow else "run")
    assert (result["html_bytes"] > 0) == mlflow
    for name in order:
        timing = result["timings"][name]
        assert timing["cli_exit"] == int(name == "compare")
        assert timing["cli_peak_mib"] > 0 and timing["cli_ms"] > 0

    summary = result["summary"]
    hits = n * 99 // 100
    assert result["replay_summary"]["observed_overlap"] == hits
    assert summary["published"]["before"] == summary["published"]["after"] == hits
    assert summary["target_losses"] == summary["target_gains"] == n // 100
    assert summary["failures"] == [
        "max_regressions",
        "max_target_losses",
        "max_snapshot_drop",
    ]
    snapshots = result["snapshots"]
    assert [row["snapshot"] for row in snapshots if row["failed"]] == ["0"]
    assert [row["published"]["before"] * 100 // row["queries"] for row in snapshots] == [
        100,
        96,
        100,
        100,
    ]
    assert [row["published"]["after"] * 100 // row["queries"] for row in snapshots] == [
        96,
        100,
        100,
        100,
    ]
    assert not list(tmp_path.iterdir())
