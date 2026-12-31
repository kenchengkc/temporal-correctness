"""Compare two retrieval runs on the same historical queries and exact rankings."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import NotRequired, TypedDict

from ._metrics import Ranking, score_ranking
from .disk import DiskIndex
from .replay import (
    Evidence,
    Query,
    Readiness,
    Result,
    Run,
    SpanInfo,
    _attach_run,
    _check_coverage,
    _references,
)
from .retrieval import VectorIndex


class Side(TypedDict):
    observed: list[Evidence]
    target_rank: int | None
    candidate_invalid: NotRequired[int]
    span: NotRequired[SpanInfo]
    candidate_span: NotRequired[SpanInfo]
    metrics: NotRequired[Ranking]


class Delta(TypedDict):
    targets: int
    before: int
    after: int
    lost: list[Evidence]
    gained: list[Evidence]


class Change(TypedDict):
    id: str
    cutoff: str
    snapshot: str
    eligible: list[str]
    baseline: Side
    challenger: Side
    published: NotRequired[Delta]
    searchable: NotRequired[Delta]
    lost_labels: NotRequired[list[str]]
    reranking: NotRequired[dict[str, list[str]]]


def _reranking(a: Side, b: Side, k: int) -> dict[str, list[str]]:
    """Follow each relevant candidate in input order, keeping its original rank."""
    groups: dict[str, list[str]] = {
        "recovered": [],
        "still_dropped": [],
        "newly_dropped": [],
        "lost_promotions": [],
        "retained_promotions": [],
        "new_promotions": [],
    }
    if "metrics" not in a:
        return groups
    old, new = [
        {hit["id"] for hit in side["observed"] if hit["status"] == "visible"}
        for side in (a, b)
    ]
    for target in a["metrics"]["candidate_targets"]:
        key = target["id"]
        if target["rank"] <= k:
            if key not in old:
                groups["recovered" if key in new else "still_dropped"].append(key)
            elif key not in new:
                groups["newly_dropped"].append(key)
        elif key in old:
            groups["retained_promotions" if key in new else "lost_promotions"].append(key)
        elif key in new:
            groups["new_promotions"].append(key)
    return groups


def _side(row: Result, pool: list[Evidence] | None, k: int, metrics: bool) -> Side:
    eligible = set(row["eligible"])
    observed = row["observed"]
    ranks = (
        i
        for i, hit in enumerate(observed, 1)
        if hit["status"] == "visible" and hit["id"] in eligible
    )
    first = next(ranks, None)
    side = Side(observed=observed, target_rank=first)
    if metrics and eligible:
        side["metrics"] = score_ranking(
            eligible, [first, *ranks] if first is not None else [], pool, k
        )
    if "span" in row:
        side["span"] = row["span"]
    if "candidate_span" in row:
        side["candidate_span"] = row["candidate_span"]
    if "stages" in row and "candidate_invalid" in row["stages"]:
        side["candidate_invalid"] = row["stages"]["candidate_invalid"]
    return side


def _delta(
    left: list[Evidence],
    right: list[Evidence],
    before: set[tuple[str, str]],
    after: set[tuple[str, str]],
) -> Delta:
    result = Delta(targets=len(left), before=0, after=0, lost=[], gained=[])
    for a, b in zip(left, right, strict=True):
        key = a["id"], a["revision"]
        old, new = key in before, key in after
        result["before"] += old
        result["after"] += new
        # Attribute each difference to the side that missed this reference hit.
        if old and not new:
            result["lost"].append(b)
        elif new and not old:
            result["gained"].append(a)
    return result


def _change(left: Result, right: Result, baseline: Side, challenger: Side) -> Change:
    after = {(h["id"], h["revision"]) for h in right["observed"]}
    result = Change(
        id=left["id"],
        cutoff=left["cutoff"],
        snapshot=left["snapshot"],
        eligible=left["eligible"],
        baseline=baseline,
        challenger=challenger,
    )
    if "as_of" in left:
        before = {(h["id"], h["revision"]) for h in left["observed"]}
        result["published"] = _delta(left["as_of"], right["as_of"], before, after)
        if "searchable" in left:
            result["searchable"] = _delta(
                left["searchable"], right["searchable"], before, after
            )
    if "metrics" in baseline:
        eligible = set(left["eligible"])
        result["lost_labels"] = [
            h["id"]
            for h in baseline["observed"]
            if h["status"] == "visible"
            and h["id"] in eligible
            and (h["id"], h["revision"]) not in after
        ]
    return result


def iter_compare(
    index: VectorIndex | DiskIndex,
    queries: Iterable[Query],
    *,
    baseline: Run,
    challenger: Run,
    k: int = 5,
    batch_size: int = 128,
    readiness: Iterable[Readiness] | None = None,
    baseline_candidates: Run | None = None,
    challenger_candidates: Run | None = None,
    metrics: bool = False,
    judged_only: bool = False,
    same_candidates: bool = False,
) -> Iterator[Change]:
    """Yield paired changes in query order. Exhaust the stream to validate coverage.

    Both systems must use the same publication and readiness clocks. Set overlap
    requires the exact visible revision. Target rank uses the first visible
    relevant document in the original response, including any invalid slots.
    With metrics=True each judged side also scores all visible relevant hits.
    judged_only implies metrics, omits exact rankings and requires a live label
    on at least one query. Visibility and log validation still cover every row.
    same_candidates checks the complete ordered revision lists on both sides
    and reports how final selection changed membership of the candidate top k.
    """
    if baseline is None or challenger is None:
        raise ValueError("expected both baseline and challenger runs")
    if same_candidates and (baseline_candidates is None or challenger_candidates is None):
        raise ValueError("same-candidates requires candidate logs on both sides")
    runs = (
        ("baseline", baseline, baseline_candidates),
        ("challenger", challenger, challenger_candidates),
    )
    n = 0
    has_labels = False
    for left, catalog, ready in _references(
        index, queries, k, batch_size, readiness, mode="judged" if judged_only else "compare"
    ):
        # Stage diagnosis annotates reference hits in place, independently per run.
        right = left.copy()
        if "as_of" in left:
            right["as_of"] = [h.copy() for h in left["as_of"]]
        if "searchable" in left:
            right["searchable"] = [h.copy() for h in left["searchable"]]
        sides: list[Side] = []
        original = None
        for row, (name, run, pool) in zip((left, right), runs, strict=True):
            try:
                candidates = _attach_run(row, catalog, ready, run, pool, k)
                if same_candidates:
                    assert candidates is not None
                    ordered = [(h["id"], h["revision"]) for h in candidates]
                    if original is not None and original != ordered:
                        raise ValueError(f"ordered candidates differ for {row['id']!r}")
                    original = ordered
                sides.append(
                    _side(row, candidates, k, metrics or judged_only or same_candidates)
                )
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{name}: {exc}") from exc
        n += 1
        has_labels = has_labels or bool(left["eligible"])
        change = _change(left, right, sides[0], sides[1])
        if same_candidates:
            change["reranking"] = _reranking(sides[0], sides[1], k)
        yield change
    for name, run, pool in runs:
        try:
            _check_coverage(n, run, pool)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    if judged_only and not has_labels:
        raise ValueError(
            "judged-only comparison requires at least one live relevant document"
        )


class Overlap(TypedDict):
    targets: int
    before: int
    after: int
    lost: int
    gained: int
    improved_queries: int
    regressed_queries: int
    tied_queries: int


class Comparison(TypedDict):
    queries: int
    eligible_queries: int
    baseline_invalid: int
    challenger_invalid: int
    target_hits_before: int
    target_hits_after: int
    target_losses: int
    target_gains: int
    target_demotions: int
    target_promotions: int
    published: NotRequired[Overlap]
    searchable: NotRequired[Overlap]


def _overlap() -> Overlap:
    return Overlap(
        targets=0,
        before=0,
        after=0,
        lost=0,
        gained=0,
        improved_queries=0,
        regressed_queries=0,
        tied_queries=0,
    )


def _counts(row: Change) -> Comparison:
    totals = Comparison(
        queries=0,
        eligible_queries=0,
        baseline_invalid=0,
        challenger_invalid=0,
        target_hits_before=0,
        target_hits_after=0,
        target_losses=0,
        target_gains=0,
        target_demotions=0,
        target_promotions=0,
    )
    if "published" in row:
        totals["published"] = _overlap()
    if "searchable" in row:
        totals["searchable"] = _overlap()
    return totals


def _add_delta(total: Overlap, delta: Delta) -> None:
    total["targets"] += delta["targets"]
    total["before"] += delta["before"]
    total["after"] += delta["after"]
    total["lost"] += len(delta["lost"])
    total["gained"] += len(delta["gained"])
    if delta["after"] > delta["before"]:
        total["improved_queries"] += 1
    elif delta["after"] < delta["before"]:
        total["regressed_queries"] += 1
    else:
        total["tied_queries"] += 1


def _add(total: Comparison, row: Change) -> None:
    if ("published" in total) != ("published" in row):
        raise ValueError("inconsistent reference ranking coverage")
    if ("searchable" in total) != ("searchable" in row):
        raise ValueError("inconsistent readiness coverage")
    if "published" in row:
        _add_delta(total["published"], row["published"])
    if "searchable" in row:
        _add_delta(total["searchable"], row["searchable"])
    total["queries"] += 1
    total["eligible_queries"] += bool(row["eligible"])
    total["baseline_invalid"] += sum(
        h["status"] != "visible" for h in row["baseline"]["observed"]
    )
    total["challenger_invalid"] += sum(
        h["status"] != "visible" for h in row["challenger"]["observed"]
    )
    a, b = row["baseline"]["target_rank"], row["challenger"]["target_rank"]
    total["target_hits_before"] += a is not None
    total["target_hits_after"] += b is not None
    if a is not None and b is not None:
        total["target_demotions"] += b > a
        total["target_promotions"] += b < a
    else:
        total["target_losses"] += a is not None
        total["target_gains"] += b is not None


def summarize_changes(rows: Iterable[Change]) -> Comparison:
    """Count paired gains and losses separately, even if they cancel in aggregate."""
    total = None
    for row in rows:
        if total is None:
            total = _counts(row)
        _add(total, row)
    if total is None:
        raise ValueError("expected at least one query")
    return total
