"""Compare query-level Polars metrics with the replay counts and source evidence."""

import json
from pathlib import Path

import polars as pl
from revision_index.mlflow import open_run
from revision_index.polars import replay_frame
from revision_index.replay import Query, Readiness, Reference, iter_replay, replay, summarize
from revision_index.retrieval import MAX_TICK, MIN_TICK, Document, VectorIndex

DEMO = Path(__file__).resolve().parents[2] / "examples" / "retrieval"


def test_trace_diagnosis_by_query() -> None:
    docs = [
        Document(**json.loads(s))
        for s in (DEMO / "documents.jsonl").read_bytes().splitlines()
    ]
    ready = [
        Readiness(**json.loads(s)) for s in (DEMO / "ready.jsonl").read_bytes().splitlines()
    ]
    queries = [
        Query(**json.loads(s)) for s in (DEMO / "queries.jsonl").read_bytes().splitlines()
    ]
    with open_run(
        DEMO / "traces.jsonl", retriever="retrieve", candidate_span="search"
    ) as run:
        report = replay(
            VectorIndex(docs, dimension=2),
            queries,
            k=2,
            observed=run.observed,
            candidates=run.candidates,
            readiness=ready,
        )
        frame = replay_frame(iter(report["queries"]))
        assert frame["trace_id"].to_list() == [run.observed[q.id].trace_id for q in queries]
        assert frame["duration_ns"].to_list() == [
            run.observed[q.id].duration_ns for q in queries
        ]
        assert run.candidates is not None
        assert frame["candidate_span_id"].to_list() == [
            run.candidates[q.id].span_id for q in queries
        ]

    assert frame.select("query_id", "dropped_hits", "missed_hits", "pending_hits").rows() == [
        ("q1", 1, 0, 0),
        ("q2", 0, 1, 0),
        ("q3", 0, 0, 1),
    ]
    for name, value in summarize(report).items():
        if name in frame.columns:
            assert frame[name].sum() == value
    assert (
        frame.select(
            pl.col("searchable_overlap").sum() / pl.col("searchable_hits").sum()
        ).item()
        == 3 / 5
    )


def test_missing_evidence_is_distinct_from_measured_zero() -> None:
    index = VectorIndex([Document("guide", 1, 0, [1])], dimension=1)
    probes = [Query("early", MIN_TICK, [1]), Query("late", MAX_TICK, [1])]
    plain = replay_frame(iter_replay(index, probes))
    frame = replay_frame(
        iter_replay(index, probes, observed={"early": [Reference("guide", 1)], "late": []})
    )
    assert frame.schema == plain.schema == replay_frame([]).schema
    assert plain["observed_hits"].to_list() == [None, None]
    assert frame.select(
        "cutoff", "as_of_hits", "observed_hits", "observed_invalid", "observed_future"
    ).rows() == [(MIN_TICK, 0, 1, 1, 1), (MAX_TICK, 1, 0, 0, 0)]
    for col in (
        "trace_id",
        "span_id",
        "duration_ns",
        "candidate_span_id",
        "candidate_duration_ns",
        "pending_hits",
        "missed_hits",
        "dropped_hits",
        "searchable_hits",
    ):
        assert frame[col].null_count() == 2
