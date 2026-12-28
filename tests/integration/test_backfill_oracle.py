"""Compare every backfill prefix with a fresh search for every subset of repairs."""

import os
import random
from itertools import combinations

from revision_index.replay import Query, Readiness, Reference, replay, summarize
from revision_index.retrieval import Document, VectorIndex

Key = tuple[str, int]


def _rank(
    docs: list[Document],
    query: Query,
    k: int,
    ready: dict[Key, int | None],
    repairs: frozenset[Key],
) -> list[Key]:
    # Resolve even deletions and pending replacements before checking the vectors.
    latest: dict[str, Document] = {}
    for doc in docs:
        if doc.available_at is None or doc.available_at > query.cutoff:
            continue
        if doc.id not in latest or latest[doc.id].revision < doc.revision:
            latest[doc.id] = doc

    scores = []
    for doc in latest.values():
        if doc.vector is None:
            continue
        key = (doc.id, doc.revision)
        tick = ready[key]
        if key not in repairs and (tick is None or tick > query.cutoff):
            continue
        # Small integer coordinates have exact products and sums in both precisions.
        score = sum(x * y for x, y in zip(doc.vector, query.vector, strict=True))
        scores.append((-score, key))
    return [key for _, key in sorted(scores)[:k]]


def _trial(seed: int) -> int:
    rng = random.Random(seed)
    docs = [
        Document("a", 2, -2, [0, 1]),
        Document("a", 10, 0, [1, 0]),
        Document("a", 11, None, [2, 2]),
        Document("a\0", 1, -2, [1, 0]),
        Document("a\0", 3, -1, None),
        Document("a\0", 2, 0, [1, 1]),  # Arriving late cannot undo a deletion.
        Document("a\0", 2**64 - 1, 1, [1, 1]),
    ]
    for name in ("é", "e\u0301"):
        for revision in (0, 2**63):
            vector = rng.choices([-1.0, 0.0, 1.0], k=2) if rng.randrange(4) else None
            docs.append(Document(name, revision, rng.choice([-2, 0, 1, None]), vector))
    rng.shuffle(docs)
    ready = {
        (d.id, d.revision): rng.choice([None, t, t + 1, t + 3])
        for d in docs
        if (t := d.available_at) is not None and d.vector is not None
    }
    schedule = [Readiness(name, rev, tick) for (name, rev), tick in ready.items()]
    rng.shuffle(schedule)
    queries = [
        Query(str(i), tick, rng.choice([[0, 0], [1, 1], [-1, 0], [0, 1]]))
        for i, tick in enumerate([0, -2, 1, -3, -1, 2, 0, 1, 4])
    ]
    k = rng.choice([1, 2, 3, 5])
    source = [_rank(docs, q, k, ready, frozenset(ready)) for q in queries]
    # Some runs deliberately drop half the searchable hits. A repair plan must
    # depend on the source and readiness clocks, irrespective of search quality.
    searchable = [_rank(docs, q, k, ready, frozenset()) for q in queries]
    observed = {
        q.id: [Reference(*key) for key in hits[::2]]
        for q, hits in zip(queries, searchable, strict=True)
    }
    report = replay(
        VectorIndex(docs, dimension=2),
        queries,
        k=k,
        readiness=iter(schedule),
        observed=observed if seed % 2 else None,
        batch_size=rng.choice([1, 4, 16]),
    )
    for expected, available, row in zip(source, searchable, report["queries"], strict=True):
        assert [(h["id"], int(h["revision"])) for h in row["as_of"]] == expected
        assert [(h["id"], int(h["revision"])) for h in row["searchable"]] == available

    # Include even irrelevant and superseded revisions in the competing plans.
    hits = {}
    for size in range(len(ready) + 1):
        for subset in combinations(ready, size):
            plan = frozenset(subset)
            hits[plan] = sum(
                len(set(expected).intersection(_rank(docs, q, k, ready, plan)))
                for expected, q in zip(source, queries, strict=True)
            )

    base = hits[frozenset()]
    total = sum(map(len, source))
    counts = summarize(report)
    assert counts["as_of_hits"] == total
    assert counts["ready_hits"] == base
    assert counts["pending_hits"] == total - base
    gains = {key: hits[frozenset([key])] - base for key in ready}
    order = sorted((key for key in ready if gains[key]), key=lambda key: (-gains[key], key))
    prefix: set[Key] = set()
    for key, step in zip(order, report["backfill"], strict=True):
        prefix.add(key)
        optimum = max(n for plan, n in hits.items() if len(plan) == len(prefix))
        assert hits[frozenset(prefix)] == optimum
        assert step == {
            "id": key[0],
            "revision": str(key[1]),
            "gain": gains[key],
            "ceiling_hits": optimum,
            "as_of_hits": total,
        }
    assert hits[frozenset(prefix)] == total
    return len(hits)


def test_every_backfill_budget() -> None:
    start = int(os.getenv("BACKFILL_SEED", "0"))
    cases = int(os.getenv("BACKFILL_CASES", "48"))
    assert cases > 0
    plans = 0
    for seed in range(start, start + cases):
        try:
            plans += _trial(seed)
        except Exception as exc:
            exc.add_note(f"Reproduce with BACKFILL_SEED={seed} BACKFILL_CASES=1")
            raise
    print(f"seeds=[{start},{start + cases}) histories={cases} subsets={plans}")
