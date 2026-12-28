"""Check every repair in an archive with one loss at each retrieval stage per query."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from revision_index.disk import DiskIndex
from revision_index.retrieval import Document

BASE = 1 << 63  # Exercise unsigned revision IDs in all three SQL lookups.


def _documents(periods: int) -> Iterator[Document]:
    for t in range(periods):
        for i, key in enumerate("abcde"):
            yield Document(key, BASE + t, t, [4 - i])


def _inputs(root: Path, periods: int) -> None:
    with DiskIndex.build(root / "docs.ri", _documents(periods), dimension=1):
        pass
    with (
        (root / "ready").open("x") as ready,
        (root / "queries").open("x") as questions,
        (root / "candidates").open("x") as candidates,
        (root / "served").open("x") as served,
    ):
        for t in range(periods):
            rev = BASE + t
            for key in "abcde":
                tick = "null" if key == "a" else str(t)
                print(f'{{"id":"{key}","revision":{rev},"ready_at":{tick}}}', file=ready)
            # Each block of eight periods gets 1+3+...+15 = 64 queries.
            for j in range(2 * (t % 8) + 1):
                q = f"{t}-{j}"
                print(f'{{"id":"{q}","cutoff":{t},"vector":[1]}}', file=questions)
                hits = _hits("cde", rev)
                print(f'{{"id":"{q}","hits":[{hits}]}}', file=candidates)
        for t in reversed(range(periods)):
            for j in reversed(range(2 * (t % 8) + 1)):
                hits = _hits("de", BASE + t)
                print(f'{{"id":"{t}-{j}","hits":[{hits}]}}', file=served)


def _hits(keys: str, rev: int) -> str:
    return ",".join(f'{{"id":"{key}","revision":{rev}}}' for key in keys)


def _verify(root: Path, periods: int, counts: dict[str, int]) -> None:
    n = periods * 8
    expected = dict(
        queries=n,
        as_of_hits=4 * n,
        pending_hits=n,
        ready_hits=3 * n,
        missed_hits=n,
        dropped_hits=n,
        # The published top four are abcd. With a pending, e fills its slot.
        candidate_hits=3 * n,
        observed_overlap=n,
        searchable_hits=4 * n,
        searchable_overlap=2 * n,
        searchable_candidate_overlap=3 * n,
        observed_invalid=0,
        candidate_invalid=0,
    )
    if not expected.items() <= counts.items():
        raise RuntimeError(f"unexpected totals: {counts}")
    order = (t for r in reversed(range(8)) for t in range(r, periods, 8))
    ceiling = 3 * n
    with (root / "plan").open() as f:
        for t, line in zip(order, f, strict=True):
            gain = 2 * (t % 8) + 1
            ceiling += gain
            if json.loads(line) != dict(
                id="a",
                revision=str(BASE + t),
                gain=gain,
                ceiling_hits=ceiling,
                as_of_hits=4 * n,
            ):
                raise RuntimeError(f"incorrect repair for period {t}")


def main() -> None:
    import resource

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--periods", type=int, default=32, help="positive multiple of 8")
    parser.add_argument("--limit", type=int, default=0, help="Linux address space in MiB")
    parser.add_argument("--directory", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.periods < 1 or args.periods % 8:
        parser.error("--periods must be a positive multiple of 8")
    if args.limit < 0 or args.limit and sys.platform != "linux":
        parser.error("--limit needs Linux and a positive value")
    if args.limit:
        cap = args.limit * 1024**2
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    with TemporaryDirectory(dir=args.directory, prefix=".trace-bench-") as tmp:
        root = Path(tmp).resolve()
        _inputs(root, args.periods)
        start = perf_counter()
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "revision_index.replay_cli",
                "docs.ri",
                "queries",
                "--archive",
                "--verify",
                "-k",
                "4",
                "--batch-size",
                "1024",
                "--readiness",
                "ready",
                "--run",
                "served",
                "--candidates",
                "candidates",
                "--min-searchable-recall",
                "0.5",
                "--backfill",
                "plan",
            ],
            cwd=root,
            env={**os.environ, "SQLITE_TMPDIR": str(root)},
            text=True,
            capture_output=True,
        )
        elapsed = perf_counter() - start
        if result.returncode:
            raise RuntimeError(result.stderr)
        _verify(root, args.periods, json.loads(result.stdout))
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        print(
            json.dumps(
                dict(
                    queries=args.periods * 8,
                    checked_repairs=args.periods,
                    cli_seconds=elapsed,
                    peak_mib=rss / (1024**2 if sys.platform == "darwin" else 1024),
                )
            )
        )


if __name__ == "__main__":
    main()
