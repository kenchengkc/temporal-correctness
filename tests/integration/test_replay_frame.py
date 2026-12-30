"""Compare query-level Polars metrics with the replay counts and source evidence."""

import gzip
import json
from pathlib import Path

import polars as pl
from revision_index.compare import iter_compare
from revision_index.mlflow import open_run
from revision_index.polars import comparison_frame, replay_frame
from revision_index.replay import Query, Readiness, Reference, iter_replay, replay, summarize
from revision_index.retrieval import MAX_TICK, MIN_TICK, Document, VectorIndex

DEMO = Path(__file__).resolve().parents[2] / "examples" / "retrieval"


def test_paired_frame_preserves_distinct_trace_ids_and_recovers_release_losses() -> None:
    path = DEMO.parent / "sklearn_history" / "rollout.json.gz"
    rows = json.loads(gzip.decompress(path.read_bytes()))["queries"]
    frame = comparison_frame(iter(rows))
    assert frame["query_id"].n_unique() == 210
    assert not (frame["baseline_trace_id"] == frame["challenger_trace_id"]).any()
    assert frame["baseline_duration_ns"].unique().to_list() == [1_000_000]
    assert frame["challenger_candidate_duration_ns"].null_count() == 210
    lost = frame.filter(
        pl.col("baseline_target_rank").is_not_null()
        & pl.col("challenger_target_rank").is_null()
    )
    assert lost["baseline_target_rank"].to_list() == [1, 1, 1]
    worse = (
        frame.group_by("snapshot")
        .agg(pl.col("published_before", "published_after").sum())
        .filter(pl.col("published_after") < pl.col("published_before"))
        .sort("snapshot")
    )
    assert worse.rows() == [("1.1.3", 145, 140), ("1.7.2", 114, 111)]


def test_paired_frame_distinguishes_empty_from_unknown_measurements() -> None:
    empty = comparison_frame([])
    index = VectorIndex([Document("a", 1, MAX_TICK, [1])], dimension=1)
    frame = comparison_frame(
        iter_compare(
            index, [Query("q", MIN_TICK, [1])], baseline={"q": []}, challenger={"q": []}
        )
    )
    assert empty.schema == frame.schema and empty.height == 0
    assert frame.select(
        "cutoff",
        "published_targets",
        "published_before",
        "searchable_before",
        "baseline_target_rank",
        "challenger_duration_ns",
    ).row(0) == (MIN_TICK, 0, 0, None, None, None)
    assert frame.schema["challenger_duration_ns"] == pl.Int64
    assert frame.schema["baseline_trace_id"] == pl.String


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
