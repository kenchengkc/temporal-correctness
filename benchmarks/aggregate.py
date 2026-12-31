"""Compare end-to-end window aggregates, including preparation, in separate workers."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from typing import Any

import duckdb
import numpy as np
import polars as pl
from revision_index.polars import aggregate_windows

from .aggregate_polars import polars_windows
from .compare import SEED, workload

# Each release expires at the earliest publication of any higher revision.
# A late older revision can already be expired at its own publication.
SQL = """
WITH intervals AS (
    SELECT *, min(available_at) OVER (
        PARTITION BY entity, event_id ORDER BY revision DESC
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS expires
    FROM revisions WHERE available_at IS NOT NULL
),
active AS (
    SELECT * FROM intervals
    WHERE NOT deleted AND (expires IS NULL OR available_at < expires)
)
SELECT count(r.event_id)::UINTEGER AS window_count,
       count(r.value)::UINTEGER AS window_valid,
       sum(r.value) AS window_sum
FROM probes p
LEFT JOIN active r
  ON p.entity = r.entity
 AND r.event_time BETWEEN p.event_start AND p.event_cutoff
 AND r.available_at <= p.known_at
 AND (r.expires IS NULL OR p.known_at < r.expires)
GROUP BY p.query_id ORDER BY p.query_id
"""
OUTPUT = ["window_count", "window_valid", "window_sum"]
ENGINES = ("sweep", "partitioned", "polars", "duckdb")


def inputs(shape: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows, probes = workload(shape, dual=True)
    # Exercise both signed values and nulls on otherwise live events.
    rows = rows.with_columns(
        pl.when(pl.col("value") % 13 != 0).then(pl.col("value") % 101 - 50).alias("value")
    )
    widths = np.random.default_rng(SEED + 1).integers(1, 129, probes.height)
    return rows, probes.with_columns(
        event_start=pl.col("event_cutoff") - pl.Series(widths * 10 - 1)
    )


def digest(out: pl.DataFrame) -> str:
    # These workloads have at most 128 live values in [-50, 50].
    # Encode nulls separately so a null sum cannot collide with zero.
    values = out.select(
        pl.all().cast(pl.Int64).fill_null(0),
        pl.col("window_sum").is_null().cast(pl.Int64).alias("missing"),
    )
    return hashlib.sha256(values.to_numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def worker(shape: str, engine: str, repeats: int) -> dict[str, Any]:
    rows, probes = inputs(shape)
    with duckdb.connect(config={"threads": 1}) as db:

        def run() -> pl.DataFrame:
            if engine == "polars":
                return polars_windows(rows, probes)
            if engine != "duckdb":
                partitions = 8 if engine == "partitioned" else 1
                return aggregate_windows(
                    rows, probes, unit="ns", partitions=partitions
                ).select(OUTPUT)
            db.register("revisions", rows.to_arrow())
            db.register("probes", probes.with_row_index("query_id").to_arrow())
            frame: pl.DataFrame = db.sql(SQL).pl()
            return frame.with_columns(pl.col("window_sum").cast(pl.Int128))

        checksum = digest(run())
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            result = run()
            times.append(round((time.perf_counter() - start) * 1000, 3))
            if result.height != probes.height or digest(result) != checksum:
                raise RuntimeError(f"inconsistent results from {engine}")
            del result
    peak_mib = None
    if sys.platform in ("linux", "darwin"):
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mib = round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1)
    return dict(
        engine=engine,
        shape=shape,
        rows=rows.height,
        windows=probes.height,
        median_ms=statistics.median(times),
        samples_ms=times,
        peak_process_mib=peak_mib,
        digest=checksum,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shape", choices=["smoke", "small", "wide"])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--worker", choices=ENGINES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    if args.worker:
        print(json.dumps(worker(args.shape, args.worker, args.repeats)))
        return

    env = dict(
        os.environ, POLARS_MAX_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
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
        )
    )
    results = []
    for engine in ENGINES:
        cmd = [
            sys.executable,
            "-m",
            "benchmarks.aggregate",
            args.shape,
            "--worker",
            engine,
            "--repeats",
            str(args.repeats),
        ]
        results.append(json.loads(subprocess.check_output(cmd, env=env)))
    if len({result["digest"] for result in results}) != 1:
        raise RuntimeError(f"window answers differ: {results}")
    for result in results:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
