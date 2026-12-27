"""Compare exact Python retrieval in fresh processes, with a bounded NumPy oracle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from revision_index.retrieval import Document, Hit

ROWS = {
    "smoke": 256,
    "small": 8_192,
    "medium": 32_768,
    "large": 131_072,
    "skew": 131_072,
    "archive": 1_048_576,
    "oversize": 8_388_608,
}
DISK_ONLY = {"archive", "oversize"}
SEED, WIDTH, QUERIES, K = 20261227, 384, 64, 10
EPOCH = 1 << 24


def _event(shape: str, slot: int) -> tuple[int, int, int | None, bool]:
    """Return ID, revision, availability and tombstone flag for one logical slot."""
    hot = ROWS[shape] // 2 if shape == "skew" else 0
    if slot < hot:
        key, rev, depth = 0, slot, hot
    else:
        key, rev = divmod(slot - hot, 4)
        key += int(hot > 0)
        depth = 4
    step = EPOCH // depth
    at = rev * step + (key * 104729 + 17) % step
    if rev + 1 < depth:
        # Some releases arrive after or alongside a higher revision.
        if slot % 23 == 1:
            at += step + step // 3
        elif slot % 29 == 2:
            at += step
    return key, rev, None if slot % 37 == 0 else at, slot % 13 == 5


def _blocks(shape: str) -> Iterator[tuple[int, list[int], NDArray[np.float32]]]:
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(SEED))
    n = ROWS[shape]
    for start in range(0, n, 1024):
        stop = min(start + 1024, n)
        # Odd multiplier permutes a power-of-two archive without retaining the order.
        slots = [(104729 * i + 12345) % n for i in range(start, stop)]
        vectors = rng.random((len(slots), WIDTH), dtype=np.float32) * 2 - 1
        yield start, slots, vectors


def _documents(shape: str) -> Iterator[Document]:
    from revision_index.retrieval import Document

    for _, slots, vectors in _blocks(shape):
        for slot, vector in zip(slots, vectors, strict=True):
            key, rev, at, deleted = _event(shape, slot)
            yield Document(f"d{key:06x}", rev, at, None if deleted else vector)


def _queries() -> tuple[NDArray[np.float32], list[int]]:
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(SEED + 1))
    queries = rng.random((QUERIES, WIDTH), dtype=np.float32) * 2 - 1
    queries[1] = 0  # Force an exact tie across all visible IDs.
    times = [-1, 2**63 - 1, EPOCH // 2, *rng.integers(EPOCH, size=QUERIES - 3).tolist()]
    return queries, times


def _digest(results: list[list[Hit]]) -> str:
    if len(results) != QUERIES:
        raise RuntimeError("wrong number of results")
    payload = [
        [(h.id, h.revision, h.available_at, h.row, h.score.hex()) for h in hits]
        for hits in results
    ]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def _reference(shape: str) -> tuple[list[list[Hit]], list[int]]:
    """Scan all revisions in fixed blocks. Never materialize a snapshot or interval tree."""
    import numpy as np
    from revision_index.retrieval import Hit

    queries, cutoffs = _queries()
    times = np.array(cutoffs, dtype=np.int64)
    best: list[list[Hit]] = [[] for _ in cutoffs]
    counts = [0] * QUERIES
    # Resolve the very long history in ascending revision order. Every later
    # known revision replaces the previous choice, including a deletion.
    hot = ROWS[shape] // 2 if shape == "skew" else 0
    chosen = np.full(QUERIES, -1, dtype=np.int64)
    for r in range(hot):
        _, _, t, deleted = _event(shape, r)
        if t is not None:
            chosen[times >= t] = -1 if deleted else r

    for start, slots, vectors in _blocks(shape):
        events = [_event(shape, slot) for slot in slots]
        keys = np.array([e[0] for e in events])
        visible = np.zeros((QUERIES, len(slots)), dtype=bool)
        for j, slot in enumerate(slots):
            _, rev, t, deleted = events[j]
            if deleted or t is None:
                continue
            if slot < hot:
                visible[:, j] = chosen == rev
                continue
            # Reject the row if ANY higher revision has been released.
            valid = times >= t
            for s in range(slot + 1, slot - rev + 4):
                later = _event(shape, s)[2]
                if later is not None:
                    valid &= times < later
            visible[:, j] = valid

        for i, q in enumerate(queries):
            rows = np.flatnonzero(visible[i])
            counts[i] += len(rows)
            if not len(rows):
                continue
            products = np.multiply(vectors[rows], q, dtype=np.float64)
            scores = np.cumsum(products, axis=1, out=products)[:, -1]
            for pos in np.lexsort((keys[rows], -scores))[:K]:
                j = int(rows[pos])
                key, rev, at, _ = events[j]
                assert at is not None
                best[i].append(Hit(f"d{key:06x}", rev, at, start + j, float(scores[pos])))
            best[i].sort(key=lambda h: (-h.score, h.id))
            del best[i][K:]
    return best, counts


def _ms(start: int) -> float:
    return round((time.perf_counter_ns() - start) / 1e6, 3)


def _measure(
    search: Callable[[], list[list[Hit]]],
    count: Callable[[int], int],
    cutoffs: list[int],
    repeats: int,
) -> dict[str, Any]:
    start = time.perf_counter_ns()
    first = search()
    first_ms = _ms(start)
    checksum = _digest(first)
    samples, cpu = [], []
    for _ in range(repeats):
        t = time.process_time_ns()
        start = time.perf_counter_ns()
        result = search()
        samples.append(_ms(start))
        cpu.append(round((time.process_time_ns() - t) / 1e6, 3))
        if _digest(result) != checksum:
            raise RuntimeError("inconsistent repeated answers")
    start = time.perf_counter_ns()
    counts = [count(t) for t in cutoffs[:3]]
    return dict(
        count_ms=_ms(start),
        counts=counts,
        digest=checksum,
        first_ms=first_ms,
        samples_ms=samples,
        cpu_ms=cpu,
        median_ms=statistics.median(samples),
    )


def _worker(args: argparse.Namespace) -> dict[str, Any]:
    # Cap the worker before importing NumPy or the Rust extension.
    import resource

    if args.limit:
        limit = args.limit * 1024**2
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    shape, phase = args.shapes[0], args.worker
    if phase == "oracle":
        best, counts = _reference(shape)
        if [len(row) for row in best] != [min(n, K) for n in counts]:
            raise RuntimeError("unexpected oracle hit count")
        result: dict[str, Any] = dict(
            counts=counts[:3], hits=sum(map(len, best)), digest=_digest(best)
        )
    elif phase == "memory":
        from revision_index.retrieval import VectorIndex

        qs, ts = _queries()
        start = time.perf_counter_ns()
        index = VectorIndex(_documents(shape), dimension=WIDTH)
        result = dict(build_ms=_ms(start))
        result.update(
            _measure(lambda: index.search_many(qs, ts, k=K), index.count, ts, args.repeats)
        )
    else:
        from revision_index.disk import DiskIndex

        qs, ts = _queries()  # Import NumPy before either build timer starts.
        if phase == "build":
            start = time.perf_counter_ns()
            with DiskIndex.build(args.path, _documents(shape), dimension=WIDTH) as archive:
                stats = archive.stats
            result = dict(
                build_ms=_ms(start),
                bytes=args.path.stat().st_size,
                stats=stats,
                fingerprint=archive.fingerprint,
            )
        elif phase == "verify":
            start = time.perf_counter_ns()
            with DiskIndex(args.path) as reader:
                reader.verify()
                result = dict(verify_ms=_ms(start), fingerprint=reader.fingerprint)
        else:
            batch = args.batches[0]
            start = time.perf_counter_ns()
            with DiskIndex(args.path) as disk:
                result = dict(open_ms=_ms(start), batch=batch)
                result.update(
                    _measure(
                        lambda: disk.search_many(qs, ts, k=K, batch_size=batch),
                        disk.count,
                        ts,
                        args.repeats,
                    )
                )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["peak_mib"] = round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1)
    return result


def _oversize_worker(cmd: list[str], env: dict[str, str], directory: Path) -> bytes:
    # A large run must leave space for other work. The parent owns the
    # temporary directory and reaps this worker before removing it.
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE) as child:
        try:
            while True:
                try:
                    output, _ = child.communicate(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    if shutil.disk_usage(directory).free < 3328 * 1024**2:
                        raise SystemExit(
                            "stopping oversize run to preserve free space"
                        ) from None
        except BaseException:
            child.kill()
            raise
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, cmd)
        return output


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shapes", nargs="+", choices=ROWS)
    p.add_argument("--batches", type=int, nargs="+", default=[64])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--limit", type=int, default=0, help="Linux disk-worker RLIMIT_AS in MiB")
    p.add_argument("--directory", type=Path, default=Path.cwd())
    p.add_argument("--memory-only", action="store_true")
    p.add_argument(
        "--verify", action="store_true", help="measure full archive verification after search"
    )
    p.add_argument(
        "--worker",
        choices=["oracle", "memory", "build", "search", "verify"],
        help=argparse.SUPPRESS,
    )
    p.add_argument("--path", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.repeats < 1 or min(args.batches) < 1 or args.limit < 0:
        p.error("repeats and batches must be positive and limit must be nonnegative")
    if sys.platform not in ("linux", "darwin") or (args.limit and sys.platform != "linux"):
        p.error("benchmark requires Linux or macOS, memory limits require Linux")
    if (args.memory_only or args.worker == "memory") and DISK_ONLY.intersection(args.shapes):
        p.error("archive and oversize are reserved for disk runs")
    if args.memory_only and (args.limit or args.verify):
        p.error("--limit and --verify apply only to disk workers")
    if args.worker:
        print(json.dumps(_worker(args)))
        return

    def run(phase: str, batch: int = QUERIES) -> dict[str, Any]:
        cmd = [
            sys.executable,
            "-m",
            "benchmarks.disk",
            shape,
            "--worker",
            phase,
            "--path",
            str(path),
            "--repeats",
            str(args.repeats),
            "--batches",
            str(batch),
        ]
        if phase in ("build", "search", "verify"):
            cmd += ["--limit", str(args.limit)]
        env = dict(
            os.environ,
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            SQLITE_TMPDIR=str(path.parent.resolve()),
        )
        if shape == "oversize":
            print(f"{shape}: {phase}", file=sys.stderr, flush=True)
            output = _oversize_worker(cmd, env, path.parent)
        else:
            output = subprocess.check_output(cmd, env=env)
        data: dict[str, Any] = json.loads(output)
        if phase in ("memory", "search"):
            if data["digest"] != oracle["digest"] or data["counts"] != oracle["counts"]:
                raise RuntimeError(f"{shape} {phase} results disagree with oracle")
        return data

    print(
        json.dumps(
            dict(
                python=platform.python_version(),
                system=platform.system(),
                machine=platform.machine(),
                numpy=version("numpy"),
                revision_index=version("revision-index"),
                sqlite=sqlite3.sqlite_version,
                ram_bytes=os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
                if sys.platform == "linux"
                else None,
                seed=SEED,
                dimension=WIDTH,
                queries=QUERIES,
                k=K,
                disk_limit_mib=args.limit or None,
            )
        ),
        flush=True,
    )
    for shape in args.shapes:
        if shape == "oversize" and shutil.disk_usage(args.directory).free < 16 * 1024**3:
            p.error("oversize requires at least 16 GiB available in --directory")
        with TemporaryDirectory(dir=args.directory, prefix=".disk-bench-") as directory:
            path = Path(directory) / "index.db"
            oracle = run("oracle")
            rows = ROWS[shape]
            deleted = len(range(5, rows, 13))
            result = dict(
                shape=shape,
                rows=rows,
                vector_bytes=(rows - deleted) * WIDTH * 4,
                oracle=oracle,
            )
            if shape not in DISK_ONLY:
                result["memory"] = run("memory")
            if not args.memory_only:
                result["build"] = run("build")
                result["search"] = [run("search", batch) for batch in args.batches]
                if args.verify:
                    verified = run("verify")
                    if result["build"]["fingerprint"] != verified["fingerprint"]:
                        raise RuntimeError("archive fingerprint changed between workers")
                    result["verify"] = verified
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
