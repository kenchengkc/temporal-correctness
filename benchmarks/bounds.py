"""Compare full interval audits with a relational oracle and a dense analytic case."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
from revision_index.bounds import audit_bounds

from benchmarks.compare import SEED, expected, peak_process_mib, workload

SQL = (Path(__file__).resolve().parents[1] / "checks" / "bounds_oracle.sql").read_text()
OUTPUT = ["audit_status", "possible_rows", "no_match_possible"]


def inputs(shape: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    if shape == "overlap":
        # Every prefix is eligible. Each row and no match are all possible.
        n = 1 << 18
        index = pl.int_range(n, eager=True)
        rows = pl.DataFrame({"event_time": index}).with_columns(
            entity=pl.lit("X"),
            event_id=index.cast(pl.String),
            revision=pl.lit(0, pl.Int64),
            earliest=pl.lit(n, pl.Int64),
            latest=pl.lit(n + 2, pl.Int64),
            value=index,
            deleted=pl.lit(False),
        )
        claims = pl.DataFrame({"event_cutoff": index}).with_columns(
            entity=pl.lit("X"),
            known_at=pl.lit(n + 1, pl.Int64),
            used_event_id=pl.lit("0"),
            used_revision=pl.lit(0, pl.Int64),
        )
        return rows, claims

    grid = "smoke" if shape == "smoke" else "small"
    rows, claims = workload(grid, dual=True)
    if shape == "few":
        claims = claims.head(16)
    positions = expected(rows, claims, grid)
    claims = (
        claims.with_row_index("query_id")
        .with_columns(
            used_event_id=rows["event_id"].gather(positions),
            used_revision=rows["revision"].gather(positions),
        )
        .with_columns(
            # Corrupt non-null claims at every seventh position to exercise negative answers.
            used_revision=pl.when(pl.col("query_id") % 7 == 0)
            .then(pl.col("used_revision") + 10)
            .otherwise("used_revision")
        )
    )
    at = pl.col("available_at")
    rows = rows.filter(at.is_not_null()).with_columns(
        earliest=at - pl.col("value") % 7, latest=at + pl.col("value") % 11
    )
    return rows, claims


def measure(shape: str, method: str, repeats: int) -> dict[str, Any]:
    rows, claims = inputs(shape)
    with duckdb.connect(config={"threads": 1}) as db:
        if method == "sql":
            db.register("revisions", rows.to_arrow())
            db.register("claims", claims.to_arrow())

        def query() -> pl.DataFrame:
            if method == "sql":
                result = db.sql(SQL).pl()
                if not isinstance(result, pl.DataFrame):
                    raise TypeError("expected a materialized frame")
                return result
            return audit_bounds(rows, claims, unit="s").select(OUTPUT)

        answer = query()
        if shape == "overlap":
            if not (
                (answer["audit_status"] == "ambiguous").all()
                and answer["no_match_possible"].all()
                and answer["possible_rows"].equals(claims["event_cutoff"] + 1)
            ):
                raise AssertionError("incorrect prefix outcome")
        times = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            result = query()
            times.append(round((time.perf_counter_ns() - start) / 1e6, 3))
            if len(result) != len(claims) or not result.equals(answer):
                raise AssertionError("unstable output")
            del result
        peak = peak_process_mib()
    return dict(
        shape=shape,
        method=method,
        rows=len(rows),
        claims=len(claims),
        median_ms=statistics.median(times),
        samples_ms=times,
        peak_process_mib=peak,
        status=dict(answer.group_by("audit_status").len().iter_rows()),
        digest=hashlib.sha256(answer.write_csv().encode()).hexdigest(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shapes", nargs="+", choices=["smoke", "few", "batch", "overlap"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--worker", choices=["rust", "sql"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.worker:
        if args.shapes[0] == "overlap" and args.worker == "sql":
            parser.error("the overlap case uses a closed-form check")
        print(json.dumps(measure(args.shapes[0], args.worker, args.repeats)))
        return

    versions = {name: version(name) for name in ("numpy", "pyarrow", "polars", "duckdb")}
    print(
        json.dumps(
            dict(
                seed=SEED,
                python=platform.python_version(),
                machine=platform.machine(),
                system=platform.system(),
                **versions,
            )
        ),
        flush=True,
    )
    env = dict(
        os.environ, POLARS_MAX_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    for shape in args.shapes:
        methods = ["rust"] if shape == "overlap" else ["rust", "sql"]
        results = []
        for method in methods:
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.bounds",
                shape,
                "--worker",
                method,
                "--repeats",
                str(args.repeats),
            ]
            results.append(json.loads(subprocess.check_output(cmd, env=env)))
        if len({result["digest"] for result in results}) != 1:
            raise AssertionError(f"output disagreement for {shape}")
        for result in results:
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
