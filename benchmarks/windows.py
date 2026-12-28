"""Compare one wide archive scan with scans that skip gaps between cutoffs."""

from __future__ import annotations

import argparse
import json
import platform
import sqlite3
import statistics
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
from revision_index.disk import DiskIndex, _ranges, _scan_sql
from revision_index.retrieval import Document

DEPTH = 64
WIDTH = 384


def _history(keys: int) -> Iterator[Document]:
    # Interleave documents and dates by permuting a power-of-two row count.
    rng = np.random.default_rng(20261228)
    for i in range(keys * DEPTH):
        slot = (104729 * i + 12345) % (keys * DEPTH)
        key, t = divmod(slot, DEPTH)
        yield Document(str(key), t, t, rng.random(WIDTH, dtype=np.float32))


def _span(ticks: list[int]) -> list[int]:
    return [min(ticks), max(ticks)]


def compare(index: DiskIndex, keys: int, repeats: int) -> None:
    qs = np.random.default_rng(42).random((64, WIDTH), dtype=np.float32)
    for size in (2, 8, 64):
        ticks = [j * (DEPTH - 1) // (size - 1) for j in range(size)] * (64 // size)
        # Keep the SQL join, vector scoring and decoder identical. Only
        # the cutoff ranges differ. Alternate order after a warmup pair.
        plans = {"span": _span, "pruned": _ranges}
        vectors = {}
        for name, bounds_for in plans.items():
            bounds = bounds_for(ticks)
            sql = _scan_sql(len(bounds) // 2)
            (vectors[name],) = index._connection.execute(
                f"SELECT count(*) FROM ({sql})", bounds
            ).fetchone()
        if vectors != {"span": keys * DEPTH, "pruned": keys * size}:
            raise RuntimeError(f"unexpected rows returned by archive scan: {vectors}")
        samples: dict[str, list[float]] = {name: [] for name in plans}
        expected = None
        for i in range(repeats + 1):
            for name in reversed(plans) if i % 2 else plans:
                with patch("revision_index.disk._ranges", plans[name]):
                    start = perf_counter()
                    hits = index.search_many(qs, ticks, k=10)
                    elapsed = 1000 * (perf_counter() - start)
                if expected is None:
                    expected = hits
                if hits != expected:
                    raise RuntimeError("records or scores differ")
                if i:
                    samples[name].append(round(elapsed, 3))
        print(
            json.dumps(
                dict(
                    cutoffs=size,
                    vectors=vectors,
                    median_ms={k: statistics.median(v) for k, v in samples.items()},
                    ms=samples,
                )
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", type=int, default=32, help="power of two")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--directory", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.keys < 1 or args.keys & (args.keys - 1) or args.repeats < 1:
        parser.error("use a power of two for keys and at least one repeat")
    with TemporaryDirectory(dir=args.directory, prefix=".disk-bench-") as directory:
        path = Path(directory) / "history.ri"
        with DiskIndex.build(path, _history(args.keys), dimension=WIDTH) as index:
            print(
                json.dumps(
                    dict(
                        python=platform.python_version(),
                        sqlite=sqlite3.sqlite_version,
                        numpy=np.__version__,
                        rows=index.stats["rows"],
                        bytes=path.stat().st_size,
                    )
                ),
                flush=True,
            )
            compare(index, args.keys, args.repeats)


if __name__ == "__main__":
    main()
