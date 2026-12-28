"""A candidate miss, a selection loss and a delayed edit have different remedies."""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from revision_index.buckets import summarize_by_time
from revision_index.disk import DiskIndex
from revision_index.replay import (
    Query,
    Readiness,
    Reference,
    backfill,
    iter_replay,
    replay,
    summarize,
    summarize_results,
)
from revision_index.retrieval import MAX_TICK, MIN_TICK, Document, VectorIndex

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "retrieval"
LAST = 2**64 - 1
DOCS = [
    Document("x", 0, MIN_TICK, [10]),
    Document("x", LAST, -2, [9]),
    Document("x", 2, 0, [20]),  # Never wins.
    Document("unpublished", 9, None, [4]),
    Document("gone", 1, -1, None),
    Document("y", 1, -1, [8]),
    Document("z", 1, -1, [7]),
    Document("w", 1, -1, [6]),
]
READY = [
    Readiness("x", 0, MIN_TICK),
    Readiness("x", LAST, MAX_TICK),
    Readiness("x", 2, None),
    Readiness("y", 1, 0),
    Readiness("z", 1, -1),
    Readiness("w", 1, -1),
]
X, Y, Z, W = Reference("x", LAST), Reference("y", 1), Reference("z", 1), Reference("w", 1)
Q = Query("probe", 0, [1])


def test_stage_order_and_spill(tmp_path: Path) -> None:
    ticks = [0, MIN_TICK, -2, MAX_TICK, *range(300), 0]
    queries = [Query(str(i), t, [1]) for i, t in enumerate(ticks)]
    observed = {q.id: [W] if q.cutoff >= 0 else [] for q in queries}
    pools = {q.id: [W, Y] if q.cutoff >= 0 else [] for q in reversed(queries)}
    with DiskIndex.build(tmp_path / "data.ri", DOCS, dimension=1) as disk:
        report = replay(
            disk,
            queries,
            k=3,
            observed=observed,
            readiness=reversed(READY),
            candidates=pools,
            batch_size=1,
        )
    rows = list(
        iter_replay(
            VectorIndex(DOCS, dimension=1),
            iter(queries),
            k=3,
            observed=observed,
            readiness=READY,
            candidates=pools,
            batch_size=29,
        )
    )
    assert rows == report["queries"]
    assert rows[0]["stages"] == {
        "ready_hits": 2,
        "pending_hits": 1,
        "dropped_hits": 1,
        "missed_hits": 1,
        "candidate_hits": 2,
        "candidate_invalid": 0,
        "searchable_hits": 3,
        "searchable_overlap": 1,
        "searchable_candidate_overlap": 2,
    }
    hits = rows[0]["as_of"]
    assert [h["outcome"] for h in hits] == ["pending", "dropped", "missed"]
    assert hits[0]["ready_at"] == str(MAX_TICK) and hits[0]["revision"] == str(LAST)
    assert hits[1]["candidate_rank"] == 2 and hits[2]["candidate_rank"] is None
    assert rows[1]["as_of"][0]["ready_at"] == str(MIN_TICK)
    assert rows[2]["stages"]["ready_hits"] == 0  # The old x stays hidden.
    assert rows[3]["as_of"][0]["outcome"] == "missed"  # Inclusive readiness.
    totals = summarize(report)
    assert totals["as_of_hits"] == sum(
        totals[k] for k in ("observed_overlap", "pending_hits", "missed_hits", "dropped_hits")
    )
    assert (
        list(backfill(iter(rows)))
        == report["backfill"]
        == [
            {
                "id": "x",
                "revision": str(LAST),
                "gain": 303,
                "ceiling_hits": totals["as_of_hits"],
                "as_of_hits": totals["as_of_hits"],
            }
        ]
    )
    buckets = list(summarize_by_time(iter(rows)))
    zero = next(b for b in buckets if b["first"] == "0")
    assert zero["counts"] == summarize_results(r for r in rows if r["cutoff"] == "0")
    assert zero["counts"]["pending_hits"] == 3


def test_candidate_only_distinguishes_stale_versions_and_wide_pools() -> None:
    old = Reference("x", 0)
    index = VectorIndex(DOCS, dimension=1)
    report = replay(
        index, [Q], k=2, observed={Q.id: [old, Y]}, candidates={Q.id: [W, Y, old, X]}
    )
    row = report["queries"][0]
    assert [h["outcome"] for h in row["as_of"]] == ["dropped", "retrieved"]
    assert row["as_of"][0]["candidate_rank"] == 4
    assert "ready_at" not in row["as_of"][0]
    counts = summarize(report)
    assert counts["observed_invalid"] == counts["candidate_invalid"] == 1
    assert counts["candidate_hits"] == 4 and counts["dropped_hits"] == 1
    assert "ready_hits" not in counts and "backfill" not in report
    with pytest.raises(ValueError, match="readiness"):
        list(backfill([row]))


@pytest.mark.parametrize(
    "schedule",
    [
        READY[:-1],
        [*READY, READY[0]],
        [*READY, Readiness("gone", 1, 0)],
        [*READY, Readiness("unpublished", 9, 0)],
        [*READY, Readiness("unknown", 0, 0)],
        [*READY[:-1], Readiness("w", 1, -2)],
        [*READY[:-1], Readiness("w", 1, True)],
        [*READY[:-1], Readiness("w", 1, MAX_TICK + 1)],
    ],
)
def test_reject_invalid_schedules_even_off_the_top_k(schedule: list[Readiness]) -> None:
    with pytest.raises((TypeError, ValueError)):
        replay(VectorIndex(DOCS, dimension=1), [Q], k=1, readiness=schedule)


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        ({"candidates": {Q.id: []}}, "require"),
        ({"observed": {Q.id: [Y]}, "candidates": {Q.id: [Z]}}, "outside"),
        ({"observed": {Q.id: []}, "candidates": {Q.id: [Z, Z]}}, "duplicate"),
        ({"observed": {Q.id: []}, "candidates": defaultdict(list)}, "missing"),
        ({"observed": {Q.id: []}, "candidates": {Q.id: [], "other": []}}, "unexpected"),
        ({"observed": {Q.id: [X]}}, "pending"),
        ({"observed": {Q.id: []}, "candidates": {Q.id: [Y, X]}}, "pending"),
    ],
)
def test_reject_inconsistent_traces(kwargs: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        replay(VectorIndex(DOCS, dimension=1), [Q], readiness=READY, **kwargs)


def test_pending_observation_outside_top_k() -> None:
    with pytest.raises(ValueError, match="pending"):
        replay(
            VectorIndex(DOCS, dimension=1),
            [Q],
            readiness=[*READY[:-1], Readiness("w", 1, None)],
            k=1,
            observed={Q.id: [W]},
        )


def test_empty_reference_and_no_observations() -> None:
    report = replay(VectorIndex([], dimension=1), [Q], readiness=[])
    assert report["backfill"] == []
    assert summarize(report)["ready_hits"] == summarize(report)["pending_hits"] == 0
    rows = replay(VectorIndex(DOCS, dimension=1), [Q], readiness=READY)["queries"]
    assert [h["outcome"] for h in rows[0]["as_of"]] == ["pending", "ready", "ready", "ready"]
    plain = replay(VectorIndex(DOCS, dimension=1), [Q])["queries"]
    with pytest.raises(ValueError, match="inconsistent"):
        summarize_results(rows + plain)


def _cli(code: int, *args: str | Path) -> dict[str, int]:
    result = subprocess.run(
        [sys.executable, "-m", "revision_index.replay_cli", *args],
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == code, (result.stdout, result.stderr)
    assert "Traceback" not in result.stderr
    return json.loads(result.stdout) if result.stdout else {}


def test_example_and_export_modes(tmp_path: Path) -> None:
    full, steps, buckets = [tmp_path / name for name in ("r", "s", "b")]
    args: list[str | Path] = [
        EXAMPLE / "documents.jsonl",
        EXAMPLE / "queries.jsonl",
        "-k",
        "2",
        "--run",
        EXAMPLE / "served.jsonl",
        "--candidates",
        EXAMPLE / "candidates.jsonl",
        "--readiness",
        EXAMPLE / "ready.jsonl",
        "--batch-size",
        "1",
    ]
    totals = _cli(0, *args, "--out", full)
    assert totals["missed_hits"] == totals["dropped_hits"] == totals["pending_hits"] == 1
    assert totals["observed_overlap"] == 3 and totals["as_of_hits"] == 6
    assert totals["searchable_overlap"] == 3 and totals["searchable_hits"] == 5
    assert totals["searchable_candidate_overlap"] == 4
    assert _cli(1, *args, "--backfill", steps, "--min-recall", "0.51") == totals
    assert json.loads(full.read_bytes())["backfill"] == [json.loads(steps.read_bytes())]
    assert _cli(0, *args, "--by-time", buckets) == totals
    assert _cli(0, *args, "--min-recall", "0.5", "--min-searchable-recall", "0.6") == totals
    assert _cli(1, *args, "--min-searchable-recall", "0.60000000000000001") == totals
    assert len(buckets.read_bytes().splitlines()) == 3
    _cli(2, *args, "--backfill", steps)
    _cli(2, *args, "--backfill", tmp_path / "other", "--jsonl", tmp_path / "rows")


def test_no_partial_plan_after_late_failure(tmp_path: Path) -> None:
    docs, qs, log, out = [tmp_path / name for name in ("d", "q", "r", "out")]
    for file, rows in ((docs, DOCS), (qs, [Q, Q]), (log, READY)):
        file.write_text("".join(json.dumps(asdict(row)) + "\n" for row in rows), "utf-8")
    _cli(2, docs, qs, "--readiness", log, "--batch-size", "1", "--backfill", out)
    _cli(2, docs, qs, "--backfill", out)
    _cli(2, docs, qs, "--candidates", log, "--out", out)
    assert not out.exists()
    assert not list(tmp_path.glob(".revision-report-*"))


def test_searchable_gate_requires_trace_and_nonempty_reference(tmp_path: Path) -> None:
    d, q, r, t, out = (tmp_path / name for name in ("d", "q", "r", "t", "out"))
    d.write_text('{"id":"x","revision":1,"available_at":0,"vector":[1]}')
    q.write_text('{"id":"q","cutoff":0,"vector":[1]}')
    r.write_text('{"id":"x","revision":1,"ready_at":null}')
    t.write_text('{"id":"q","hits":[]}')
    args = (d, q, "--min-searchable-recall", "0", "--jsonl", out)
    _cli(2, *args, "--run", t)
    _cli(2, *args, "--readiness", r)
    _cli(2, *args, "--run", t, "--readiness", r)
    assert not out.exists()
    assert _cli(0, d, q, "--run", t, "--readiness", r)["searchable_hits"] == 0
