"""Exhaust paired top-two outputs against five hand-ranked historical snapshots."""

from itertools import permutations, product

from revision_index.compare import Delta, Side, iter_compare
from revision_index.replay import Query, Readiness, Reference
from revision_index.retrieval import Document, VectorIndex

Ranking = tuple[Reference, ...]
EDIT = 2**53 + 1
LAST = 2**64 - 1
OLD, NEW = Reference("a", 1), Reference("a", LAST)
B, C, UNKNOWN = Reference("b", 1), Reference("c", 1), Reference("absent", 1)
CHOICES = (OLD, NEW, B, C, UNKNOWN)

# At EDIT the higher revision hides OLD immediately. C replaces NEW until
# its embedding arrives. On equal scores, a precedes c.
PUBLISHED: dict[int, Ranking] = {
    -1: (),
    0: (OLD, B),
    EDIT: (B, NEW),
    EDIT + 1: (B, NEW),
    EDIT + 2: (NEW, C),
}
SEARCHABLE = {**PUBLISHED, EDIT: (B, C)}
STATUS = {
    -1: ("future", "future", "future", "future", "unknown"),
    0: ("visible", "future", "visible", "future", "unknown"),
    EDIT: ("superseded", "visible", "visible", "visible", "unknown"),
    EDIT + 1: ("superseded", "visible", "visible", "visible", "unknown"),
    EDIT + 2: ("superseded", "visible", "deleted", "visible", "unknown"),
}


def _check_side(side: Side, served: Ranking, states: dict[Reference, str]) -> None:
    assert [(h["id"], h["revision"], h["status"]) for h in side["observed"]] == [
        (h.id, str(h.revision), states[h]) for h in served
    ]
    # Invalid results still occupy a rank. C is visible but never labeled.
    ranks = [
        i
        for i, hit in enumerate(served, 1)
        if states[hit] == "visible" and hit.id in {"a", "b"}
    ]
    assert side["target_rank"] == (ranks[0] if ranks else None)


def _check_delta(delta: Delta, targets: Ranking, before: Ranking, after: Ranking) -> None:
    assert delta["targets"] == len(targets)
    assert delta["before"] == sum(h in before for h in targets)
    assert delta["after"] == sum(h in after for h in targets)
    # Only the challenger pool includes all non-a candidates. Only the
    # baseline pool includes every version of a.
    assert [(h["id"], h["revision"], h["outcome"]) for h in delta["lost"]] == [
        (h.id, str(h.revision), "missed" if h.id == "a" else "dropped")
        for h in targets
        if h in before and h not in after
    ]
    assert [(h["id"], h["revision"], h["outcome"]) for h in delta["gained"]] == [
        (h.id, str(h.revision), "dropped" if h.id == "a" else "missed")
        for h in targets
        if h in after and h not in before
    ]


def test_every_pair_of_ordered_lists_across_edit_readiness_and_deletion() -> None:
    docs = [
        Document("c", 1, EDIT, [2]),
        Document("b", 2, EDIT + 2, None),
        Document("a", LAST, EDIT, [2]),
        Document("b", 1, 0, [3]),
        Document("a", 1, 0, [4]),
    ]
    schedule = [
        Readiness("a", 1, 0),
        Readiness("a", LAST, EDIT + 1),
        Readiness("b", 1, 0),
        Readiness("c", 1, EDIT),
    ]
    outputs = [hits for n in range(3) for hits in permutations(CHOICES, n)]
    queries: list[Query] = []
    baseline, challenger = {}, {}
    left_pool, right_pool = {}, {}
    for before, after, tick in product(outputs, outputs, PUBLISHED):
        allowed = tuple(h for h in CHOICES if tick != EDIT or h != NEW)
        if any(h not in allowed for h in before + after):
            continue
        key = str(len(queries))
        queries.append(
            Query(key, tick, [1], snapshot=f"r{tick}", relevant=["b", "absent", "a"])
        )
        baseline[key], challenger[key] = before, after
        left_pool[key] = tuple(h for h in allowed if h in before or h.id == "a")
        right_pool[key] = tuple(h for h in allowed if h in after or h.id != "a")

    changes = iter_compare(
        VectorIndex(docs, dimension=1),
        iter(queries),
        k=2,
        batch_size=11,
        readiness=reversed(schedule),
        baseline=baseline,
        challenger=dict(reversed(challenger.items())),
        baseline_candidates=left_pool,
        challenger_candidates=right_pool,
    )
    for q, row in zip(queries, changes, strict=True):
        assert (row["id"], row["cutoff"], row["snapshot"]) == (
            q.id,
            str(q.cutoff),
            q.snapshot,
        )
        states = dict(zip(CHOICES, STATUS[q.cutoff], strict=True))
        live = {h.id for h in CHOICES if states[h] == "visible"}
        assert row["eligible"] == [name for name in q.relevant if name in live]
        left, right = baseline[q.id], challenger[q.id]
        _check_side(row["baseline"], left, states)
        _check_side(row["challenger"], right, states)
        _check_delta(row["published"], PUBLISHED[q.cutoff], left, right)
        _check_delta(row["searchable"], SEARCHABLE[q.cutoff], left, right)
    assert len(queries) == 4 * 26**2 + 17**2
