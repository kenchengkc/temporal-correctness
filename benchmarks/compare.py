"""Cold build and warm batch timings in isolated, single-threaded workers.

Run as a module from the repository root. The driver compares ALL output
positions before reporting results. No timing thresholds or estimated speedups.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
from revision_index.polars import FrameIndex

SQL = (Path(__file__).resolve().parents[1] / "checks" / "oracle.sql").read_text()
# entity count, events per entity, revision count, number of probes
SHAPES = {
    "smoke": (16, 16, 2, 256),
    "small": (256, 32, 2, 16_384),
    "wide": (2048, 128, 4, 1_000_000),
    "hot": (1, 262_144, 4, 1_000_000),
}
SEED = 20261227


def workload(shape: str, dual: bool) -> tuple[pl.DataFrame, pl.DataFrame]:
    groups, events, revisions, queries = SHAPES[shape]
    rng = np.random.default_rng(SEED)
    n = groups * events * revisions
    key = rng.permutation(n)
    slot, revision = np.divmod(key, revisions)
    group, event = np.divmod(slot, events)
    event_time = event * 10
    # Most revisions arrive later. Some arrive out of order, tie or never arrive.
    available = event_time + 2 * revision + rng.integers(-2, 12, n)
    rows = pl.DataFrame(
        {
            "entity": group,
            "event_id": event,
            "revision": revision,
            "event_time": event_time,
            "available_at": available,
            "value": key,
            "deleted": rng.random(n) < 0.12,
        }
    ).with_columns(
        pl.col("entity", "event_id").cast(pl.String),
        pl.when(pl.col("value") % 37 != 0).then("available_at").alias("available_at"),
    )
    cutoff = rng.integers(-1, 10 * events + 2, queries)
    probes = pl.DataFrame(
        {"entity": rng.integers(groups, size=queries), "event_cutoff": cutoff}
    )
    probes = probes.with_columns(pl.col("entity").cast(pl.String))
    if dual:
        probes = probes.with_columns(
            pl.Series("known_at", cutoff + rng.integers(-12, 42, queries))
        )
    return rows, probes


def expected(rows: pl.DataFrame, probes: pl.DataFrame, shape: str) -> pl.Series:
    """Independent vector oracle specific to the regular synthetic grid.

    Unshuffle into [entity, event, revision] order. Search backwards by event
    only for the probes still unresolved. Revision rank is the last axis.
    """
    _, events, revisions, _ = SHAPES[shape]
    inverse = np.empty(len(rows), dtype=np.int64)
    inverse[rows["value"].to_numpy()] = np.arange(len(rows))
    arrival = rows["available_at"].fill_null(2**63 - 1).to_numpy()
    deleted = rows["deleted"].to_numpy()
    key = probes["entity"].cast(pl.Int64).to_numpy()
    known = probes["known_at" if "known_at" in probes else "event_cutoff"].to_numpy()
    event = np.minimum(probes["event_cutoff"].to_numpy() // 10, events - 1)
    result = np.full(len(probes), -1, dtype=np.int64)
    pending = np.flatnonzero(event >= 0)
    while pending.size:
        base = (key[pending] * events + event[pending]) * revisions
        for revision in reversed(range(revisions)):
            pos = inverse[base + revision]
            visible = arrival[pos] <= known[pending]
            live = visible & ~deleted[pos]
            result[pending[live]] = pos[live]
            # A visible deletion rules out the entire event.
            base = base[~visible]
            pending = pending[~visible]
        event[result < 0] -= 1
        pending = np.flatnonzero((event >= 0) & (result < 0))
    return pl.Series(result).replace(-1, None)


def prepare(
    method: str,
    rows: pl.DataFrame,
    probes: pl.DataFrame,
) -> tuple[Callable[[], pl.Series], dict[str, int]]:
    if method == "sql":
        db = duckdb.connect(config={"threads": 1})
        if "known_at" not in probes:
            probes = probes.with_columns(pl.col("event_cutoff").alias("known_at"))
        db.register("revisions", rows.with_row_index("source_row").to_arrow())
        db.register("probes", probes.with_row_index("query_id").to_arrow())

        def sql_query() -> pl.Series:
            answer = db.sql(SQL).pl().to_series()
            if not isinstance(answer, pl.Series):
                raise TypeError("expected a single result column")
            return answer

        return sql_query, {}

    index = FrameIndex(rows, unit="ns", single_clock=method != "history")
    if method == "asof":
        # Count compilation and materialization as setup, and sorting the
        # unordered probes and restoring their order as part of every query.
        points = index.change_points()

        def query() -> pl.Series:
            return (
                probes.with_row_index()
                .sort("event_cutoff")
                .join_asof(points, by="entity", on="event_cutoff", check_sortedness=False)
                .sort("index")["source_row"]
            )

        return query, index.stats
    return lambda: index.positions(probes), index.stats


def digest(result: pl.Series) -> str:
    raw = result.cast(pl.Int64).fill_null(-1).to_numpy().astype("<i8", copy=False)
    return hashlib.sha256(raw.tobytes()).hexdigest()


def peak_process_mib() -> float | None:
    peak_mib = None
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mib = round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1)
    return peak_mib


def worker(shape: str, dual: bool, method: str, repeats: int) -> dict[str, Any]:
    rows, probes = workload(shape, dual)
    if method == "reference":
        return {"digest": digest(expected(rows, probes, shape))}
    start = time.perf_counter_ns()
    query, stats = prepare(method, rows, probes)
    setup = (time.perf_counter_ns() - start) / 1e6
    # Untimed warm-up; all timed answers must reproduce this same digest.
    checksum = digest(query())
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = query()
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
        if len(result) != len(probes) or digest(result) != checksum:
            raise RuntimeError(f"inconsistent {method} answers")
        del result
    return dict(
        shape=shape,
        clocks=2 if dual else 1,
        method=method,
        rows=len(rows),
        probes=len(probes),
        setup_ms=round(setup, 3),
        median_ms=round(statistics.median(elapsed), 3),
        samples_ms=[round(x, 3) for x in elapsed],
        peak_process_mib=peak_process_mib(),
        digest=checksum,
        stats=stats,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shapes", choices=SHAPES, nargs="+")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--worker",
        choices=["history", "timeline", "asof", "sql", "reference"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--dual", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.worker:
        print(json.dumps(worker(args.shapes[0], args.dual, args.worker, args.repeats)))
        return

    def measure(shape: str, dual: bool, method: str) -> dict[str, Any]:
        cmd = [
            sys.executable,
            "-m",
            "benchmarks.compare",
            shape,
            "--worker",
            method,
            "--repeats",
            str(args.repeats),
        ]
        if dual:
            cmd.append("--dual")
        env = dict(
            os.environ, POLARS_MAX_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
        )
        data: dict[str, Any] = json.loads(subprocess.check_output(cmd, env=env))
        return data

    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                machine=platform.machine(),
                system=platform.system(),
                polars=pl.__version__,
                numpy=np.__version__,
                duckdb=duckdb.__version__,
                seed=SEED,
            )
        ),
        flush=True,
    )
    for shape in args.shapes:
        for dual in [False, True]:
            methods = ["history"] if dual else ["history", "timeline", "asof"]
            if shape in ("smoke", "small"):
                methods.append("sql")
            reference = measure(shape, dual, "reference")
            for method in methods:
                result = measure(shape, dual, method)
                if result["digest"] != reference["digest"]:
                    raise RuntimeError(
                        f"{method} disagrees with reference on {shape}, dual={dual}"
                    )
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
