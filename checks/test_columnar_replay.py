"""End-to-end recall canary. Set BUCKETS_PER_RELEASE=25000 for a million queries."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

WIDTH = 384
PER_BUCKET = 10
RELEASES = 4


def test_single_miss_in_interleaved_parquet_replay(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    per_release = int(os.getenv("BUCKETS_PER_RELEASE", "3"))
    assert per_release > 0
    buckets = RELEASES * per_release
    n = PER_BUCKET * buckets
    origin = -(n // 2)
    # The final input row deliberately misses the true winner. Every returned
    # revision is visible, so only the per-period gate should reject this run.
    missed = n - 1
    basis = np.eye(WIDTH, dtype=np.float32)
    keys = [f"d{i:03d}" for i in range(WIDTH)]
    slots = np.arange(WIDTH * RELEASES)
    revisions = slots // WIDTH
    pl.DataFrame(
        {
            "id": keys * RELEASES,
            "revision": revisions,
            "available_at": origin + revisions * per_release * PER_BUCKET,
            "vector": basis[(slots + revisions) % WIDTH],
        }
    ).write_parquet(tmp_path / "docs.parquet", row_group_size=103)

    # Visit every bucket once before returning to its next tick. A replay
    # grouped by contiguous query runs would emit ten fragments per bucket.
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("cutoff", pa.int64()),
            ("vector", pa.list_(pa.float32(), WIDTH)),
        ]
    )
    with pq.ParquetWriter(tmp_path / "queries.parquet", schema) as writer:
        for start in range(0, n, 4096):
            rows = np.arange(start, min(start + 4096, n))
            coordinates = basis[rows % WIDTH].ravel()
            vectors = pa.FixedSizeListArray.from_arrays(coordinates, WIDTH)
            ticks = origin + (rows % buckets) * PER_BUCKET + rows // buckets
            writer.write_table(
                pa.Table.from_arrays(
                    [
                        pa.array([str(i) for i in range(start, start + len(rows))]),
                        pa.array(ticks),
                        vectors,
                    ],
                    schema=schema,
                )
            )

    with (tmp_path / "trace.jsonl").open("x", encoding="ascii") as trace:
        for i in reversed(range(n)):
            revision = i % buckets // per_release
            # The source matrix rotates by one coordinate per revision.
            key = keys[(i - revision + int(i == missed)) % WIDTH]
            hit = {"id": key, "revision": revision}
            print(json.dumps({"id": str(i), "hits": [hit]}), file=trace)

    def run(code: int, module: str, *args: str) -> dict[str, int]:
        proc = subprocess.run(
            [sys.executable, "-m", f"revision_index.{module}_cli", *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == code, (proc.stdout, proc.stderr)
        return dict(json.loads(proc.stdout))

    run(
        0,
        "archive",
        "build",
        "docs.parquet",
        "archive.ri",
        "--parquet",
        "--dimension",
        str(WIDTH),
    )
    counts = run(
        1,
        "replay",
        "archive.ri",
        "queries.parquet",
        "--archive",
        "--verify",
        "--parquet",
        "--run",
        "trace.jsonl",
        "-k",
        "1",
        "--min-recall",
        "0.95",
        "--min-bucket-recall",
        "0.95",
        "--by-time",
        "periods.jsonl",
        "--bucket-ticks",
        str(PER_BUCKET),
    )
    assert counts["queries"] == counts["observed_hits"] == counts["as_of_hits"] == n
    assert counts["observed_overlap"] == n - 1 and counts["observed_invalid"] == 0
    assert counts["latest_invalid"] == 3 * n // 4
    with (tmp_path / "periods.jsonl").open(encoding="utf-8") as periods:
        for j, line in zip(range(buckets), periods, strict=True):
            bucket = json.loads(line)
            tick = origin + j * PER_BUCKET
            assert (bucket["first"], bucket["last"]) == (
                str(tick),
                str(tick + PER_BUCKET - 1),
            )
            assert bucket["counts"]["as_of_hits"] == PER_BUCKET
            assert bucket["counts"]["observed_overlap"] == PER_BUCKET - int(
                j == missed % buckets
            )
            assert bucket["observed_status"]["visible"] == PER_BUCKET
            assert bucket["latest_status"]["future"] == (
                PER_BUCKET if j < 3 * per_release else 0
            )
