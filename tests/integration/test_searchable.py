"""Check exact retrieval after indexing delay against snapshots built from raw rows."""

import os
import random
import struct
from pathlib import Path

from revision_index.buckets import summarize_by_time
from revision_index.disk import DiskIndex
from revision_index.replay import (
    Query,
    Readiness,
    Reference,
    iter_replay,
    replay,
    summarize,
    summarize_results,
)
from revision_index.retrieval import MAX_TICK, MIN_TICK, Document, VectorIndex

LAST = 2**64 - 1
Ranking = list[tuple[Reference, float]]


def test_swapping_fallbacks_hides_a_search_failure() -> None:
    index = VectorIndex(
        [
            Document("pending", 1, 0, [2, 2]),
            Document("left", 1, 0, [1, 0]),
            Document("right", 1, 0, [0, 1]),
        ],
        dimension=2,
    )
    ready = [Readiness("pending", 1, 1), Readiness("left", 1, 0), Readiness("right", 1, 0)]
    qs = [Query("a", 0, [1, 0]), Query("b", 0, [0, 1])]
    x, y = Reference("left", 1), Reference("right", 1)
    good, bad = {"a": [x], "b": [y]}, {"a": [y], "b": [x]}
    original = replay(index, qs, k=1, observed=good, readiness=ready)
    swapped = replay(index, qs, k=1, observed=bad, readiness=ready)
    assert original["backfill"] == swapped["backfill"]
    before, after = summarize(original), summarize(swapped)
    assert before["observed_overlap"] == after["observed_overlap"] == 0
    assert before["observed_invalid"] == after["observed_invalid"] == 0
    assert before["pending_hits"] == after["pending_hits"] == 2
    assert before["searchable_hits"] == after["searchable_hits"] == 2
    assert before["searchable_overlap"] == 2
    assert after["searchable_overlap"] == 0

    # A dropped fallback and a fallback missed at candidate generation.
    pools = {"a": [y, x], "b": [x]}
    report = replay(index, qs, k=1, observed=bad, readiness=ready, candidates=pools)
    a, b = [q["searchable"][0] for q in report["queries"]]
    assert (a["candidate_rank"], a["outcome"]) == (2, "dropped")
    assert (b["candidate_rank"], b["outcome"]) == (None, "missed")
    assert summarize(report)["searchable_candidate_overlap"] == 1
    (bucket,) = summarize_by_time(report["queries"])
    assert bucket["counts"] == summarize(report)
    plain = replay(index, qs, k=1, observed=bad, candidates=pools)
    assert all("searchable" not in row for row in plain["queries"])
    assert not any(key.startswith("searchable") for key in summarize(plain))


def test_pending_edits_and_deletions_mask_old_vectors(tmp_path: Path) -> None:
    docs = [
        Document("x", 0, MIN_TICK, [1]),
        Document("x", 9, -1, [2]),
        Document("x", 2, 0, [3]),  # Arrives later, loses on revision.
        Document("x", 10, 4, None),  # Deletes revision 9 before its vector arrives.
        Document("x", LAST, MAX_TICK - 1, [4]),
    ]
    ready = [
        Readiness("x", 0, MIN_TICK),
        Readiness("x", 2, 0),
        Readiness("x", 9, 6),
        Readiness("x", LAST, MAX_TICK),
    ]
    # Force more than 128 disjoint ranges and more than 256 time buckets.
    ticks = [MAX_TICK, 6, MIN_TICK, 0, -1, MAX_TICK - 1, *range(-300, 301, 2), 0, MAX_TICK]
    qs = [Query(str(i), t, [1]) for i, t in enumerate(ticks)]
    rows = list(
        iter_replay(VectorIndex(docs, dimension=1), qs, readiness=ready, batch_size=7)
    )
    with DiskIndex.build(tmp_path / "data.ri", docs, dimension=1) as disk:
        assert replay(disk, qs, readiness=ready, batch_size=len(qs))["queries"] == rows
    for q, row in zip(qs, rows, strict=True):
        expected = ["0"] if q.cutoff < -1 else [str(LAST)] if q.cutoff == MAX_TICK else []
        assert [h["revision"] for h in row["searchable"]] == expected
    for bucket in summarize_by_time(rows):
        t = int(bucket["first"])
        expected_count = ticks.count(t) if t < -1 or t == MAX_TICK else 0
        assert bucket["counts"]["searchable_hits"] == expected_count


def test_tied_fallbacks_require_the_right_revision() -> None:
    docs = [
        Document("a\0", 2, 0, [1]),
        Document("a", 0, 0, [1]),
        Document("a", LAST, 1, [1]),
        Document("first", 1, 0, [2]),
    ]
    schedule = [Readiness(d.id, d.revision, None if d.id == "first" else 1) for d in docs]
    stale = {"q": [Reference("a", 0)]}
    row = replay(
        VectorIndex(docs, dimension=1),
        [Query("q", 1, [1])],
        k=1,
        readiness=schedule,
        observed=stale,
        candidates=stale,
    )["queries"][0]
    (hit,) = row["searchable"]
    assert (hit["id"], hit["revision"], hit["outcome"]) == ("a", str(LAST), "missed")
    assert row["stages"]["searchable_candidate_overlap"] == 0
    assert row["stages"]["searchable_overlap"] == 0


def _f32(x: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", x))[0])


def _rank(
    docs: list[Document], q: Query, ready: dict[Reference, int | None]
) -> tuple[Ranking, Ranking]:
    # Resolve all winners before inspecting tombstones or vector readiness.
    current: dict[str, Document] = {}
    for d in docs:
        if d.available_at is None or d.available_at > q.cutoff:
            continue
        if d.id not in current or current[d.id].revision < d.revision:
            current[d.id] = d
    scores = []
    for d in current.values():
        if d.vector is None:
            continue
        score = 0.0
        for x, y in zip(d.vector, q.vector, strict=True):
            score += _f32(x) * _f32(y)
        scores.append((Reference(d.id, d.revision), score))
    scores.sort(key=lambda item: (-item[1], item[0].id))
    available = [(r, s) for r, s in scores if (t := ready[r]) is not None and t <= q.cutoff]
    return scores, available


def test_sparse_readiness_across_disk_blocks(tmp_path: Path) -> None:
    # Interleave shadowed rows so archive positions have gaps. The 4,609
    # winning windows span two scanner blocks. The last requires 512 + 1 binds.
    rng = random.Random(728)
    docs = [Document(str(i), 1, 0, [i]) for i in range(4607)]
    docs.extend(Document(str(i), 0, 0, None) for i in range(0, 4607, 3))
    rng.shuffle(docs)
    docs.extend([Document("best", 1, 0, [5000]), Document("best", LAST, 3, [6000])])
    ticks = [None, 1, MAX_TICK, 0, 2]
    ready = {Reference(str(i), 1): ticks[i % len(ticks)] for i in range(4607)}
    ready[Reference("best", 1)] = 0
    ready[Reference("best", LAST)] = MAX_TICK
    schedule = [Readiness(r.id, r.revision, t) for r, t in ready.items()]
    rng.shuffle(schedule)
    qs = [Query(str(t), t, [1]) for t in (MAX_TICK, 0, 3, 1, 2)]
    with DiskIndex.build(tmp_path / "data.ri", docs, dimension=1) as disk:
        rows = replay(disk, qs, k=11, readiness=schedule)["queries"]
    for q, row in zip(qs, rows, strict=True):
        ranking, available = _rank(docs, q, ready)
        for hits, expected in [(row["as_of"], ranking), (row["searchable"], available)]:
            assert [
                (Reference(h["id"], int(h["revision"])), h["score"]) for h in hits
            ] == expected[:11]


def _trial(path: Path, seed: int) -> None:
    rng = random.Random(seed)
    coords = [0.0, -1.0, 0.1, 0.3, 1.0, 2.0**-149, -(2.0**127)]
    ticks = [MIN_TICK, -9, -1, 0, 3, 20, MAX_TICK]
    docs = []
    ready = {}
    for key in ("a", "a\0", "é", "e\u0301", "2", "10"):
        for rev in rng.sample([0, 4, 2**63, LAST], rng.randrange(5)):
            at = rng.choice([None, *ticks])
            vector = rng.choices(coords, k=3) if rng.randrange(5) else None
            docs.append(Document(key, rev, at, vector))
            if at is not None and vector is not None:
                ready[Reference(key, rev)] = rng.choice([None, at, at, min(MAX_TICK, at + 1)])
    rng.shuffle(docs)
    schedule = [Readiness(r.id, r.revision, t) for r, t in ready.items()]
    rng.shuffle(schedule)
    probes = [*ticks, 0, MIN_TICK + 1, 1, MAX_TICK - 1]
    rng.shuffle(probes)
    qs = [
        Query(str(i), t, rng.choices(coords, k=3) if i else [0, 0, 0])
        for i, t in enumerate(probes)
    ]
    k = rng.choice([1, 2, 3, 8])
    observed: dict[str, list[Reference]] = {}
    pools: dict[str, list[Reference]] = {}
    rankings = [_rank(docs, q, ready) for q in qs]
    for q, (_, available) in zip(qs, rankings, strict=True):
        pool = [r for r, _ in available if rng.randrange(3)]
        rng.shuffle(pool)
        pools[q.id] = pool
        observed[q.id] = pool[::2][:k]

    run = observed if seed % 3 else None
    candidates = pools if seed % 3 == 2 else None
    rows = list(
        iter_replay(
            VectorIndex(docs, dimension=3),
            qs,
            k=k,
            readiness=iter(schedule),
            observed=run,
            candidates=candidates,
            batch_size=rng.choice([1, 4, 20]),
        )
    )
    with DiskIndex.build(path, docs, dimension=3) as disk:
        report = replay(
            disk,
            qs,
            k=k,
            readiness=reversed(schedule),
            observed=run,
            candidates=candidates,
            batch_size=rng.choice([1, 5, 20]),
        )
        assert report["queries"] == rows
    path.unlink()
    releases = {Reference(d.id, d.revision): str(d.available_at) for d in docs}
    for q, row, (ranking, available) in zip(qs, rows, rankings, strict=True):
        for hits, expected in [(row["as_of"], ranking), (row["searchable"], available)]:
            for h, (ref, score) in zip(hits, expected[:k], strict=True):
                assert (h["id"], h["revision"]) == (ref.id, str(ref.revision))
                assert h["score"] == score and h["status"] == "visible"
                assert h["available_at"] == releases[ref]
                tick = ready[ref]
                assert h["ready_at"] == (None if tick is None else str(tick))
                assert ("candidate_rank" in h) == (candidates is not None)
                if candidates is not None:
                    pool = candidates[q.id]
                    assert h["candidate_rank"] == (
                        pool.index(ref) + 1 if ref in pool else None
                    )
                if tick is None or tick > q.cutoff:
                    assert h["outcome"] == "pending"
                elif run is None:
                    assert h["outcome"] == "ready"
                elif ref in run[q.id]:
                    assert h["outcome"] == "retrieved"
                elif candidates is not None and ref in candidates[q.id]:
                    assert h["outcome"] == "dropped"
                else:
                    assert h["outcome"] == "missed"
        keys = {ref for ref, _ in available[:k]}
        counts = {"searchable_hits": len(keys)}
        if run is not None:
            counts["searchable_overlap"] = len(keys.intersection(run[q.id]))
        if candidates is not None:
            counts["searchable_candidate_overlap"] = len(keys.intersection(candidates[q.id]))
        assert {
            n: v for n, v in row["stages"].items() if n.startswith("searchable")
        } == counts
    total = sum(min(k, len(available)) for _, available in rankings)
    assert summarize_results(rows)["searchable_hits"] == total


def test_searchable_against_raw_snapshot_scan(tmp_path: Path) -> None:
    start = int(os.getenv("SEARCHABLE_SEED", "0"))
    cases = int(os.getenv("SEARCHABLE_CASES", "48"))
    assert cases > 0
    for seed in range(start, start + cases):
        try:
            _trial(tmp_path / "index.ri", seed)
        except Exception as exc:
            exc.add_note(f"Reproduce with SEARCHABLE_SEED={seed} SEARCHABLE_CASES=1")
            raise
