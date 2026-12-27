"""Audit a reverse-ordered trace with analytically known top-one answers."""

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
from tempfile import TemporaryDirectory

WIDTH = 384
EPOCHS = 4


def _key(j: int) -> str:
    return f"d{j:03d}"


def _query(i: int) -> tuple[str, int, int]:
    basis = i % WIDTH
    epoch = (i + i // WIDTH) % EPOCHS
    return f"q{i:012d}", epoch, (basis - epoch) % WIDTH


def _observation(i: int, clean: bool) -> tuple[int, int] | None:
    _, epoch, target = _query(i)
    group = i // 4 % 10
    if clean or group >= 4:
        return target, epoch
    if group == 0:
        return None
    if group == 1:
        return target, EPOCHS  # nonexistent revision
    if group == 2:
        return target, epoch ^ 1  # adjacent release, alternating future and stale
    return (target + 1) % WIDTH, epoch  # visible but irrelevant


def _generate(root: Path, n: int, clean: bool) -> None:
    # Cache just one serialized basis per coordinate. The query and trace
    # streams never retain earlier queries or model outputs.
    vectors = [
        json.dumps([int(i == j) for i in range(WIDTH)], separators=(",", ":"))
        for j in range(WIDTH)
    ]
    with (root / "docs.jsonl").open("x", encoding="ascii") as f:
        for epoch in range(EPOCHS):
            for key in range(WIDTH):
                vector = vectors[(key + epoch) % WIDTH]
                f.write(
                    f'{{"id":"{_key(key)}","revision":{epoch},"available_at":{epoch},'
                    f'"vector":{vector}}}\n'
                )
    with (root / "queries.jsonl").open("x", encoding="ascii") as f:
        for i in range(n):
            qid, epoch, target = _query(i)
            f.write(
                f'{{"id":"{qid}","cutoff":{epoch},"vector":{vectors[i % WIDTH]},'
                f'"relevant":["{_key(target)}"]}}\n'
            )
    with (root / "run.jsonl").open("x", encoding="ascii") as f:
        for i in reversed(range(n)):
            hit = _observation(i, clean)
            ref = "" if hit is None else f'{{"id":"{_key(hit[0])}","revision":{hit[1]}}}'
            f.write(f'{{"id":"{_query(i)[0]}","hits":[{ref}]}}\n')


def _expected(n: int, clean: bool) -> dict[str, int]:
    # Every complete 384-query block visits each epoch 96 times. The next
    # partial block starts at the block number modulo four.
    blocks, tail = divmod(n, WIDTH)
    final = blocks * (WIDTH // EPOCHS) + (tail + blocks % EPOCHS) // EPOCHS
    # In each 40-query trace period four slots are dedicated to each error
    # type. This also counts arbitrary prefixes and incomplete final batches.
    cycles, rest = divmod(0 if clean else n, 40)
    empty, unknown, shifted, wrong = (
        4 * cycles + max(0, min(4, rest - start)) for start in (0, 4, 8, 12)
    )
    correct = n - empty - unknown - shifted - wrong
    return dict(
        queries=n,
        eligible_queries=n,
        latest_hits=n,
        as_of_hits=n,
        filtered_hits=final,
        latest_queries_with_invalid_hits=n - final,
        as_of_target_hits=n,
        filtered_target_hits=final,
        filtered_overlap=final,
        latest_changed_rankings=n - final,
        latest_id_overlap=final,
        latest_invalid=n - final,
        observed_hits=n - empty,
        observed_invalid=unknown + shifted,
        observed_unknown=unknown,
        observed_overlap=correct,
        observed_target_hits=correct,
    )


def _evidence(key: int, rev: int, at: int, score: float | None) -> dict[str, object]:
    if rev >= EPOCHS:
        status = "unknown"
    elif rev > at:
        status = "future"
    elif rev < at:
        status = "superseded"
    else:
        status = "visible"
    return dict(
        id=_key(key),
        revision=str(rev),
        available_at=str(rev) if rev < EPOCHS else None,
        score=score,
        status=status,
    )


def _check_rows(path: Path, n: int, clean: bool) -> None:
    with path.open(encoding="utf-8") as f:
        for i, line in zip(range(n), f, strict=True):
            qid, epoch, target = _query(i)
            final = EPOCHS - 1
            latest = _evidence((i - final) % WIDTH, final, epoch, 1.0)
            ref = _observation(i, clean)
            expected = dict(
                id=qid,
                text="",
                cutoff=str(epoch),
                snapshot=str(epoch),
                visible=WIDTH,
                relevant=[_key(target)],
                eligible=[_key(target)],
                latest=[latest],
                filtered=[latest] if epoch == final else [],
                as_of=[_evidence(target, epoch, epoch, 1.0)],
                observed=[] if ref is None else [_evidence(*ref, epoch, None)],
            )
            if json.loads(line) != expected:
                raise RuntimeError(f"unexpected replay result for {qid}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=257)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0, help="Linux address-space cap in MiB")
    parser.add_argument("--clean", action="store_true", help="use correct observations only")
    parser.add_argument(
        "--check-rows", action="store_true", help="write and check all results"
    )
    parser.add_argument("--directory", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.queries < 1 or args.batch_size < 1 or args.limit < 0:
        parser.error("queries and batch size must be positive and limit must be nonnegative")
    if sys.platform not in ("linux", "darwin") or (args.limit and sys.platform != "linux"):
        parser.error("benchmark requires Linux or macOS, memory limits require Linux")

    import resource

    if args.limit:
        limit = args.limit * 1024**2
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    with TemporaryDirectory(dir=args.directory, prefix=".trace-bench-") as directory:
        root = Path(directory).resolve()
        _generate(root, args.queries, args.clean)
        inputs = sum(p.stat().st_size for p in root.iterdir())
        cmd = [
            sys.executable,
            "-m",
            "revision_index.replay_cli",
            "docs.jsonl",
            "queries.jsonl",
            "--run",
            "run.jsonl",
            "-k",
            "1",
            "--min-recall",
            "1",
            "--batch-size",
            str(args.batch_size),
        ]
        if args.check_rows:
            cmd += ["--jsonl", "results.jsonl"]
        env = dict(os.environ, SQLITE_TMPDIR=str(root), TMPDIR=str(root))
        start = time.perf_counter_ns()
        run = subprocess.run(
            cmd, cwd=root, env=env, capture_output=True, text=True, check=False
        )
        wall_ms = (time.perf_counter_ns() - start) / 1e6
        # The measured CLI is this driver's only child.
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        expected = _expected(args.queries, args.clean)
        if run.returncode != (0 if args.clean else 1) or run.stderr:
            raise RuntimeError(f"unexpected CLI exit {run.returncode}: {run.stderr}")
        actual = json.loads(run.stdout)
        if actual != expected or any(type(value) is not int for value in actual.values()):
            raise RuntimeError(f"summary mismatch: expected {expected}, got {run.stdout}")
        output_bytes = 0
        if args.check_rows:
            path = root / "results.jsonl"
            _check_rows(path, args.queries, args.clean)
            output_bytes = path.stat().st_size

    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                system=platform.system(),
                machine=platform.machine(),
                revision_index=version("revision-index"),
                sqlite=sqlite3.sqlite_version,
                dimension=WIDTH,
                documents=WIDTH * EPOCHS,
                batch_size=args.batch_size,
                clean=args.clean,
                input_bytes=inputs,
                output_bytes=output_bytes,
                limit_mib=args.limit or None,
                cli_ms=round(wall_ms, 3),
                cli_peak_mib=round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1),
                cli_exit=run.returncode,
                checked_rows=args.queries if args.check_rows else 0,
                summary=actual,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
