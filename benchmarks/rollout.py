"""Time paired comparison and two separate replays with equal 99% recall."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sqlite3
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from . import trace


def _generate(root: Path, n: int, mlflow: bool) -> None:
    trace._write_panel(root, n)
    with (
        (root / "baseline.jsonl").open("x", encoding="ascii") as left,
        (root / "challenger.jsonl").open("x", encoding="ascii") as right,
    ):
        for i in reversed(range(n)):
            _, epoch, target = trace._query(i)
            # Every aligned quartet visits all four epochs, even when the basis
            # wraps at 384. In one quartet per 100 queries swap two correct hits
            # for different live documents, one in each run.
            selected = i % 100 < trace.EPOCHS
            exact = target, epoch
            other = (target + 1) % trace.WIDTH, epoch
            before = other if selected and epoch == 1 else exact
            after = other if selected and epoch == 0 else exact
            left.write(trace._trace_row(i, before, mlflow=mlflow) + "\n")
            right.write(trace._trace_row(i, after, mlflow=mlflow, trace_offset=n) + "\n")


def _counts(n: int, lost: int, gained: int) -> dict[str, object]:
    # The single relevant ID is also the unique exact match. Every query wins
    # on at least one side, so all ties have a target at rank one on both.
    return dict(
        queries=n,
        eligible_queries=n,
        baseline_invalid=0,
        challenger_invalid=0,
        target_hits_before=n - gained,
        target_hits_after=n - lost,
        target_losses=lost,
        target_gains=gained,
        target_demotions=0,
        target_promotions=0,
        published=dict(
            targets=n,
            before=n - gained,
            after=n - lost,
            lost=lost,
            gained=gained,
            regressed_queries=lost,
            improved_queries=gained,
            tied_queries=n - lost - gained,
        ),
    )


def _check(actual: object, expected: object) -> None:
    # Keep integer counts distinct from booleans and floats.
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise RuntimeError(f"summary mismatch: expected {expected}, got {actual}")


def _measure(
    root: Path, command: list[str], exit_code: int
) -> tuple[dict[str, float], object]:
    env = dict(os.environ, SQLITE_TMPDIR=str(root), TMPDIR=str(root))
    # wait4 reports this child alone. RUSAGE_CHILDREN would retain the largest
    # earlier peak. A file keeps even a verbose failure from blocking on a pipe.
    with TemporaryFile(dir=root) as output:
        start = time.perf_counter_ns()
        with subprocess.Popen(
            [sys.executable, "-m", *command],
            cwd=root,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        ) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
        wall_ms = (time.perf_counter_ns() - start) / 1e6
        output.seek(0)
        if child.returncode != exit_code:
            raise RuntimeError(
                f"unexpected exit {child.returncode}: {output.read().decode()}"
            )
        summary = json.load(output)
    return dict(
        cli_ms=round(wall_ms, 3),
        cli_peak_mib=round(
            usage.ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024), 1
        ),
        cli_exit=exit_code,
    ), summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=1000, help="positive multiple of 100")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--mlflow", action="store_true", help="use MLflow retriever traces")
    parser.add_argument("--compare-first", action="store_true", help="time paired CLI first")
    parser.add_argument("--html-limit", type=int, help="also write a bounded review page")
    parser.add_argument("--directory", type=Path, default=Path.cwd())
    args = parser.parse_args()
    n = args.queries
    if n < 1 or n % 100:
        parser.error("queries must be a positive multiple of 100")
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.html_limit is not None and args.html_limit < 1:
        parser.error("HTML limit must be positive")
    if sys.platform not in ("linux", "darwin"):
        parser.error("benchmark requires Linux or macOS")

    panel = ["docs.jsonl", "queries.jsonl", "-k", "1", "--batch-size", str(args.batch_size)]
    if args.mlflow:
        panel += ["--retriever", "retrieve"]
    replay = [
        "revision_index.replay_cli",
        *panel,
        "--min-recall",
        "0.99",
        "--mlflow" if args.mlflow else "--run",
    ]
    compare = [
        "revision_index.compare_cli",
        *panel,
        "--baseline",
        "baseline.jsonl",
        "--challenger",
        "challenger.jsonl",
        "--by-snapshot",
        "snapshots.jsonl",
        "--max-recall-drop",
        "0",
        "--max-regressions",
        "0",
        "--max-target-losses",
        "0",
        "--max-snapshot-drop",
        "0",
    ]
    if args.html_limit:
        compare += ["--html", "review.html", "--html-limit", str(args.html_limit)]
    mistakes = n // 100
    expected = trace._expected(n, clean=True)
    expected["observed_overlap"] = expected["observed_target_hits"] = n - mistakes
    order = ["baseline", "challenger"]
    order.insert(0 if args.compare_first else 2, "compare")
    times: dict[str, dict[str, float]] = {}
    with TemporaryDirectory(dir=args.directory, prefix=".rollout-bench-") as directory:
        root = Path(directory).resolve()
        _generate(root, n, args.mlflow)
        inputs = sum(p.stat().st_size for p in root.iterdir())
        traces = sum(
            (root / f"{side}.jsonl").stat().st_size for side in ("baseline", "challenger")
        )
        for name in order:
            if name == "compare":
                times[name], summary = _measure(root, compare, 1)
                _check(
                    summary,
                    dict(
                        **_counts(n, mistakes, mistakes),
                        failures=[
                            "max_regressions",
                            "max_target_losses",
                            "max_snapshot_drop",
                        ],
                    ),
                )
            else:
                times[name], single = _measure(root, [*replay, f"{name}.jsonl"], 0)
                _check(single, expected)
        with (root / "snapshots.jsonl").open(encoding="utf-8") as output:
            snapshots = [json.loads(line) for line in output]
        html_bytes = (root / "review.html").stat().st_size if args.html_limit else 0
        _check(
            snapshots,
            [
                dict(
                    snapshot=str(epoch),
                    failed=epoch == 0,
                    **_counts(
                        n // 4, mistakes if epoch == 0 else 0, mistakes if epoch == 1 else 0
                    ),
                )
                for epoch in range(4)
            ],
        )

    replay_ms = times["baseline"]["cli_ms"] + times["challenger"]["cli_ms"]
    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                system=platform.system(),
                machine=platform.machine(),
                revision_index=version("revision-index"),
                sqlite=sqlite3.sqlite_version,
                dimension=trace.WIDTH,
                documents=trace.WIDTH * trace.EPOCHS,
                batch_size=args.batch_size,
                trace_format="mlflow" if args.mlflow else "run",
                trace_bytes=traces,
                html_limit=args.html_limit,
                html_bytes=html_bytes,
                input_bytes=inputs,
                order=order,
                timings=times,
                replay_ms=round(replay_ms, 3),
                replay_over_compare=round(replay_ms / times["compare"]["cli_ms"], 3),
                replay_summary=single,
                summary=summary,
                snapshots=snapshots,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
