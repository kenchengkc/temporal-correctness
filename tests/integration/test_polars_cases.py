import json
import platform
import shlex
import subprocess
import sys

import polars as pl


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "checks.polars_cases", *args], capture_output=True, text=True
    )


def test_seed_range_checks_both_entities_key_types_and_engines() -> None:
    run = _run("--seed", "17", "--cases", "3")
    assert run.returncode == 0, run.stderr
    summary = json.loads(run.stdout)
    assert summary["seed"] == 17
    assert summary["cases"] == 3
    assert summary["comparisons"] == 24
    assert _run("--cases", "0").returncode == 2


def test_planted_leak_reduces_to_two_revisions_and_replays_identically() -> None:
    run = _run("--seed", "17", "--cases", "3", "--event-time-only")
    assert run.returncode == 1, run.stderr
    report = json.loads(run.stdout)
    assert report["seed"] == 17
    assert report["python"] == platform.python_version()
    assert report["polars"] == pl.__version__
    assert report["expected"]["match"] == {"event_id": "é", "revision": 1, "value": 101}
    assert report["actual"]["match"] == {"event_id": "é", "revision": 2, "value": 109}
    assert report["input_rows"] > 2
    original, correction = sorted(report["rows"], key=lambda r: r["revision"])
    assert original["entity"] == correction["entity"] == report["entity"]
    assert original["event_time"] == correction["event_time"] == report["cutoff"]
    assert original["available_at"] == report["cutoff"]
    assert correction["available_at"]["ticks"] > report["cutoff"]["ticks"]
    command = shlex.split(report["replay"])
    assert command[:3] == ["python", "-m", "checks.polars_cases"]
    replay = _run(*command[3:])
    assert replay.returncode == 1
    assert json.loads(replay.stdout) == report
