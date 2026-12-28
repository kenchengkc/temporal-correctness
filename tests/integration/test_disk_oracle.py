"""Cross-check disk retrieval directly against the original unsorted rows."""

from __future__ import annotations

import os
import random
import struct
import subprocess
import sys
from collections.abc import Iterator
from itertools import combinations_with_replacement
from pathlib import Path

import pytest
from revision_index.disk import DiskIndex
from revision_index.replay import Query, Reference, replay
from revision_index.retrieval import Document, Hit

MIN, MAX, LAST = -(2**63), 2**63 - 1, 2**64 - 1
IDS = ("\0", "a", "a\0", "a\0b", "é", "e\u0301", "A", "10", "2", "🚀")
PROBES = (MAX, -1, 0, MIN, 2, 1, MAX - 1, MIN + 1, -2, 0, 3)


def _f32(x: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", x))[0])


def _oracle(rows: list[Document], q: list[float], cutoff: int) -> list[Hit]:
    # No window boundaries, ID encoding, sort-by-revision or heap in this oracle.
    # A higher released revision defeats a row even when it deletes the ID.
    hits = []
    for i, d in enumerate(rows):
        if d.available_at is None or d.available_at > cutoff or d.vector is None:
            continue
        if any(
            other.id == d.id
            and other.revision > d.revision
            and other.available_at is not None
            and other.available_at <= cutoff
            for other in rows
        ):
            continue
        score = 0.0
        for x, y in zip(d.vector, q, strict=True):
            score += _f32(x) * _f32(y)
        hits.append(Hit(d.id, d.revision, d.available_at, i, score))
    return sorted(hits, key=lambda h: (-h.score, h.id))


def _trial(path: Path, seed: int) -> None:
    rng = random.Random(seed)
    width = rng.choice([1, 2, 4, 7, 10])
    coords = [-0.0, 0.0, -1.0, 1.0, 0.1, 2.0**-149, -(2.0**127), 2.0**127]
    times = [MIN, -2, -1, 0, 0, 1, 2, MAX, None]
    rows = []
    for name in rng.sample(IDS, rng.randrange(len(IDS) + 1)):
        versions = sorted({0, 1, 2, MAX, MAX + 1, LAST, rng.getrandbits(64)})
        for rev in rng.sample(versions, rng.randint(1, len(versions))):
            vector = rng.choices(coords, k=width) if rng.randrange(4) else None
            rows.append(Document(name, rev, rng.choice(times), vector))
    rng.shuffle(rows)
    vectors = [rng.choices(coords, k=width) for _ in PROBES]
    vectors[0] = [0.0] * width  # Force score ties.
    expected = [_oracle(rows, q, t) for q, t in zip(vectors, PROBES, strict=True)]
    k = rng.choice([0, 1, 2, 3, 5, 10, 64])
    batch = rng.choice([1, 2, 4, 11, 128])

    with DiskIndex.build(path, iter(rows), dimension=width) as original:
        assert original.search(vectors[0], cutoff=MAX, k=k) == expected[0][:k]
    with DiskIndex(path) as reopened:
        # Every release time is probed, so every nonempty live window is counted.
        assert reopened.stats["versions"] == len({h.row for hits in expected for h in hits})
        assert reopened.stats["unknown"] == sum(d.available_at is None for d in rows)
        assert reopened.stats["rows"] == len(rows)
        assert reopened.stats["dimension"] == width
        assert [reopened.count(t) for t in PROBES] == [len(hits) for hits in expected]
        actual = reopened.search_many(map(iter, vectors), iter(PROBES), k=k, batch_size=batch)
        assert actual == [hits[:k] for hits in expected]


def test_reopened_search(tmp_path: Path) -> None:
    """Set DISK_SEED to replay a failing case and DISK_CASES to extend the run."""
    start = int(os.getenv("DISK_SEED", "0"))
    cases = int(os.getenv("DISK_CASES", "32"))
    assert cases > 0
    path = tmp_path / "test.index"
    for seed in range(start, start + cases):
        try:
            _trial(path, seed)
        except Exception as exc:
            exc.add_note(f"Reproduce with DISK_SEED={seed} DISK_CASES=1")
            raise
        path.unlink()
    assert not list(tmp_path.iterdir())


def test_replay_keeps_exact_versions_and_diagnoses(tmp_path: Path) -> None:
    rows = [
        Document("x", 0, MIN, [7]),
        Document("x", LAST, MAX, [3]),
        Document("x", MAX + 1, 0, None),
        Document("x", MAX, 1, [8]),  # A late older revision cannot restore x.
        Document("x", LAST - 1, None, [9]),
        Document("x\0", 2, 0, [5]),
        Document("x\0", 3, 0, [4]),
    ]
    probes = [Query(str(t), t, [1], relevant=["x", "x\0"]) for t in [MIN, 1, MAX]]
    refs = [Reference(d.id, d.revision) for d in rows] + [Reference("absent", 0)]
    with DiskIndex.build(tmp_path / "index", rows, dimension=1) as store:
        report = replay(
            store, iter(probes), k=8, observed={q.id: refs for q in probes}, batch_size=2
        )
    early, middle, final = report["queries"]
    assert [q["eligible"] for q in (early, middle, final)] == [["x"], ["x\0"], ["x", "x\0"]]
    assert [h["status"] for h in middle["observed"]] == [
        "deleted",
        "future",
        "deleted",
        "deleted",
        "unknown",
        "superseded",
        "visible",
        "unknown",
    ]
    assert [h["revision"] for h in middle["filtered"]] == ["3"]
    assert final["as_of"] == final["latest"]
    for result, q in zip(report["queries"], probes, strict=True):
        assert [(h["id"], h["revision"], h["score"]) for h in result["as_of"]] == [
            (h.id, str(h.revision), h.score) for h in _oracle(rows, [1], q.cutoff)
        ]


def test_stream_freezes_reused_row_buffers(tmp_path: Path) -> None:
    def documents() -> Iterator[Document]:
        buf = [1.0]
        yield Document("A", 1, 0, buf)
        buf[0] = -1.0
        yield Document("B", 1, 0, buf)

    def vectors() -> Iterator[list[float]]:
        buf = [0.0]
        for score in [1.0, -2.0, 3.0]:
            buf[0] = score
            yield buf

    with DiskIndex.build(tmp_path / "index", documents(), dimension=1) as index:
        hits = index.search_many(vectors(), [0, 0, 0], k=1, batch_size=2)
        queries = (Query(str(i), 0, v) for i, v in enumerate(vectors()))
        report = replay(index, queries, k=1, batch_size=2)
    expected = [("A", 1.0), ("B", 2.0), ("A", 3.0)]
    assert [(h.id, h.score) for [h] in hits] == expected
    assert [
        (q["as_of"][0]["id"], q["as_of"][0]["score"]) for q in report["queries"]
    ] == expected


def test_two_readers_and_unusual_filename(tmp_path: Path) -> None:
    path = tmp_path / ("data # %2F 演示" + ("?" if os.name != "nt" else "") + ".index")
    with DiskIndex.build(path, [Document("x", LAST, MAX, [1])], dimension=1) as first:
        data = path.read_bytes()
        with DiskIndex(path) as second:
            assert first.count(MAX) == second.count(MAX) == 1
        assert first.search([2], cutoff=MAX) == [Hit("x", LAST, MAX, 0, 2)]
    assert path.read_bytes() == data
    assert list(tmp_path.iterdir()) == [path]


def test_duplicate_or_failed_input_never_publishes(tmp_path: Path) -> None:
    path = tmp_path / "index"
    row = Document("a", LAST, None, [1])
    with pytest.raises(ValueError):
        DiskIndex.build(path, [row, Document("b", LAST, 0, [2]), row], dimension=1)

    def broken() -> Iterator[Document]:
        yield row
        raise RuntimeError("lost source stream")

    with pytest.raises(RuntimeError, match="lost source stream"):
        DiskIndex.build(path, broken(), dimension=1)
    assert not list(tmp_path.iterdir())


def test_publication_race_preserves_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "index"

    def race() -> Iterator[Document]:
        yield Document("first", 1, 0, [1])
        with path.open("xb") as other:
            other.write(b"other publisher")

    with pytest.raises(FileExistsError):
        DiskIndex.build(path, race(), dimension=1)
    assert path.read_bytes() == b"other publisher"
    assert list(tmp_path.iterdir()) == [path]


def test_abrupt_exit_does_not_publish_partial_archive(tmp_path: Path) -> None:
    path = tmp_path / "index"
    code = """
import os, sys
from pathlib import Path
from revision_index.disk import DiskIndex
from revision_index.retrieval import Document

def rows():
    for i in range(1024):
        yield Document(str(i), 1, 0, [i])
    os._exit(27)

DiskIndex.build(Path(sys.argv[1]), rows(), dimension=1)
"""
    result = subprocess.run([sys.executable, "-c", code, path], check=False, timeout=30)
    assert result.returncode == 27
    assert not path.exists()
    # Abrupt termination can strand unpublished staging data. Retrying the
    # same destination must produce a fresh index with no residue in its rows.
    with DiskIndex.build(path, [Document("new", 1, 0, [1])], dimension=1) as index:
        assert index.search([1], cutoff=0) == [Hit("new", 1, 0, 0, 1)]


def test_absent_and_truncated_archives(tmp_path: Path) -> None:
    path = tmp_path / "index"
    with pytest.raises(FileNotFoundError):
        DiskIndex(path)
    assert not path.exists()
    with DiskIndex.build(path, [], dimension=1):
        pass
    path.write_bytes(path.read_bytes()[:10])
    with pytest.raises(ValueError):
        DiskIndex(path)
    assert path.stat().st_size == 10


def test_every_window_and_cutoff_subset(tmp_path: Path) -> None:
    from revision_index.disk import _ranges, _scan_sql

    # A revision and an optional deletion realize every closed interval.
    ticks = [MIN, MIN + 1, -1, 0, 8, MAX - 1, MAX]
    if os.getenv("FULL_WINDOWS") == "1":
        ticks = sorted(ticks + [-10000, -420, -11, -7, -2, 1, 2, 7, 10])
    docs: list[Document] = []
    intervals = {}
    for lo, hi in combinations_with_replacement(ticks, 2):
        key = str(len(docs))
        intervals[len(docs)] = lo, hi
        docs.append(Document(key, 1, lo, [1]))
        if hi < MAX:
            docs.append(Document(key, 2, hi + 1, None))

    with DiskIndex.build(tmp_path / "windows", docs, dimension=1) as db:
        for mask in range(1, 1 << len(ticks)):
            probes = [t for i, t in enumerate(ticks) if mask & (1 << i)]
            bounds = _ranges(probes)
            rows = db._connection.execute(_scan_sql(len(bounds) // 2), bounds)
            assert [r[0] for r in rows] == [
                pos
                for pos, (lo, hi) in intervals.items()
                if any(lo <= t <= hi for t in probes)
            ]


def test_prune_only_windows_that_miss_every_cutoff(tmp_path: Path) -> None:
    from revision_index.disk import _MAX_RANGES, _ranges, _scan_sql

    history = [Document("rev", t, t, [1]) for t in range(600)] + [
        Document("all", 1, MIN, [2]),
        Document("tail", 1, MAX, [3]),
        Document("deleted", 1, 20, [4]),
        Document("deleted", 2, 40, None),
    ]
    with DiskIndex.build(tmp_path / "intervals", history, dimension=1) as db:
        rng = random.Random(843)
        # Cover both ends of every branch, singleton probes, and coalescing
        # when the number of gaps exceeds the SQL parameter budget.
        for n in [1, 2, 4, 7, 31, 64, 126, 127, 128, 129, 200]:
            ticks = [MIN, 21, 20, 20, 19, 40, MAX] + rng.sample(range(50, 600, 2), n)
            rng.shuffle(ticks)
            bounds = _ranges(ticks)
            ranges = len(bounds) // 2
            assert ranges <= _MAX_RANGES
            filtered = list(db._connection.execute(_scan_sql(ranges), bounds))
            ids = [r[0] for r in filtered]
            expected = {t for t in ticks if 0 <= t < 600} | {599, 600, 601, 602}
            assert expected.issubset(ids)
            if n + 4 <= _MAX_RANGES:
                assert ids == sorted(expected)
            # A large batch may return extra rows from SQLite. They must
            # never count as visible or change a single score.
            result = db.search_many([[1]] * len(ticks), ticks, k=4, batch_size=1000)
            for t, hits in zip(ticks, result, strict=True):
                want = ([601] if t == MAX else []) + [600]
                if t >= 0:
                    want.append(min(599, t))
                if 20 <= t < 40:
                    want.insert(0, 602)
                assert [h.row for h in hits] == want
