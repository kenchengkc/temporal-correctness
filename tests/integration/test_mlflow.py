"""End-to-end MLflow replay checks, with no tracking service or SDK required."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from revision_index.mlflow import open_run
from revision_index.replay import Query, Reference, render_html, replay
from revision_index.retrieval import Document, VectorIndex

DEMO = Path(__file__).resolve().parents[2] / "examples" / "retrieval"


def _trace() -> dict[str, Any]:
    return {
        "info": {"trace_id": "tr-" + "1".zfill(32), "state": "OK"},
        "data": {
            "spans": [
                {
                    "name": "retrieve",
                    "trace_id": "AAAAAAAAAAAAAAAAAAAAAQ==",
                    "span_id": "AAAAAAAAAAI=",
                    "start_time_unix_nano": 1700000000000000000,
                    "end_time_unix_nano": 1700000000000000123,
                    "status": {"code": "STATUS_CODE_OK"},
                    "attributes": {
                        "mlflow.traceRequestId": json.dumps("tr-" + "1".zfill(32)),
                        "mlflow.spanType": '"RETRIEVER"',
                        "mlflow.spanInputs": json.dumps(
                            {"query_id": "q", "cutoff": 3, "query": "private prompt"}
                        ),
                        "mlflow.spanOutputs": json.dumps(
                            [
                                {
                                    "id": "guide",
                                    "metadata": {"revision": 1},
                                    "page_content": "private passage",
                                }
                            ]
                        ),
                    },
                }
            ]
        },
    }


def _write(tmp_path: Path, *rows: dict[str, Any]) -> Path:
    path = tmp_path / "traces.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in rows), encoding="utf-8")
    return path


def _cli(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "revision_index.replay_cli", *map(str, args)],
        text=True,
        capture_output=True,
        check=False,
    )


def test_span_uses_explicit_cutoff_and_omits_content(tmp_path: Path) -> None:
    index = VectorIndex([Document("guide", 1, 4, [1])], dimension=1)
    path = _write(tmp_path, _trace())
    with open_run(path, retriever="retrieve") as run:
        assert run.candidates is None
        assert run.observed["q"].hits == (Reference("guide", 1),)
        report = replay(index, [Query("q", 3, [1])], observed=run.observed)
        row = report["queries"][0]
        assert row["observed"][0]["status"] == "future"
        assert row["span"] == {
            "trace_id": "tr-" + "1".zfill(32),
            "span_id": "2".zfill(16),
            "duration_ns": "123",
        }
        assert "private" not in json.dumps(report)
        assert "private" not in render_html(report)
        with pytest.raises(ValueError, match="cutoff"):
            replay(index, [Query("q", 4, [1])], observed=run.observed)


def test_mlflow_matches_prior_diagnosis(tmp_path: Path) -> None:
    docs = DEMO / "documents.jsonl"
    queries = DEMO / "queries.jsonl"
    args = [docs, queries, "--readiness", DEMO / "ready.jsonl", "-k", 2, "--min-recall", 0.9]
    plain = _cli(
        *args,
        "--run",
        DEMO / "served.jsonl",
        "--candidates",
        DEMO / "candidates.jsonl",
        "--jsonl",
        tmp_path / "run",
    )
    traced = _cli(
        *args,
        "--mlflow",
        DEMO / "traces.jsonl",
        "--retriever",
        "retrieve",
        "--candidate-span",
        "search",
        "--jsonl",
        tmp_path / "traced",
        "--batch-size",
        1,
    )
    assert plain.returncode == traced.returncode == 1, traced.stderr
    assert traced.stdout == plain.stdout
    for before, after in zip(
        (tmp_path / "run").read_text().splitlines(),
        (tmp_path / "traced").read_text().splitlines(),
        strict=True,
    ):
        row = json.loads(after)
        observed = row.pop("span")
        candidates = row.pop("candidate_span")
        assert observed["trace_id"] == candidates["trace_id"]
        assert observed["span_id"] != candidates["span_id"]
        assert row == json.loads(before)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("name", "retrieve_1", "no span named"),
        ("trace_id", "AAAAAAAAAAAAAAAAAAAAAg==", "IDs differ"),
        ("span_id", "AAAAAAAAAAA=", "invalid span_id"),
        ("span_id", "***", "base64"),
        ("end_time_unix_nano", 1, "end time"),
        ("status", {"code": "STATUS_CODE_ERROR"}, "successful"),
        ("mlflow.spanType", '"LLM"', "RETRIEVER"),
        ("mlflow.traceRequestId", '"other"', "IDs differ"),
        ("mlflow.spanInputs", '{"query_id":"q"}', "missing cutoff"),
        ("mlflow.spanInputs", '{"query_id":"q","cutoff":true}', "integer"),
        ("mlflow.spanInputs", '{"query_id":"q","cutoff":3,"cutoff":4}', "duplicate"),
        ("mlflow.spanInputs", '{"query_id":"","cutoff":4}', "query_id"),
        ("mlflow.spanOutputs", None, "spanOutputs"),
        ("mlflow.spanOutputs", "null", "list of documents"),
        ("mlflow.spanOutputs", '[{"id":"x","metadata":{}}]', "missing revision"),
        ("mlflow.spanOutputs", '[{"id":"x","metadata":{"revision":true}}]', "integer"),
        ("mlflow.spanOutputs", '[{"id":"x","metadata":{"revision":-1}}]', "revision"),
    ],
)
def test_bad_spans_fail_with_line_number(
    tmp_path: Path, field: str, value: object, error: str
) -> None:
    trace = _trace()
    span = trace["data"]["spans"][0]
    target = span["attributes"] if field.startswith("mlflow.") else span
    if value is None:
        del target[field]
    else:
        target[field] = value
    path = _write(tmp_path, trace)
    with pytest.raises(ValueError, match=f"traces.jsonl:1: .*{error}") as exc:
        with open_run(path, retriever="retrieve"):
            pytest.fail("accepted malformed span")
    assert "private prompt" not in str(exc.value)
    assert "private passage" not in str(exc.value)


def test_location_qualified_trace_ids(tmp_path: Path) -> None:
    trace = _trace()
    attrs = trace["data"]["spans"][0]["attributes"]
    key = "trace:/catalog.schema.traces/" + "1".zfill(32)
    trace["info"]["trace_id"] = key
    attrs["mlflow.traceRequestId"] = json.dumps(key)
    with open_run(_write(tmp_path, trace), retriever="retrieve") as run:
        assert run.observed["q"].trace_id == key
    for invalid in [
        key[:-1] + "2",
        key.replace("catalog.schema.traces", ""),
        key.replace("schema", "a/b"),
    ]:
        trace["info"]["trace_id"] = invalid
        attrs["mlflow.traceRequestId"] = json.dumps(invalid)
        with pytest.raises(ValueError, match="IDs differ"):
            with open_run(_write(tmp_path, trace), retriever="retrieve"):
                pytest.fail("accepted a malformed location or mismatched ID")


def test_missing_export_or_trace_data_is_never_a_miss(tmp_path: Path) -> None:
    trace = _trace()
    for rows, error in [
        ([], "empty MLflow"),
        ([{**trace, "data": {"spans": []}}], "no spans"),
        ([{**trace, "info": {**trace["info"], "state": "ERROR"}}], "successful trace"),
        ([trace, trace], "duplicate"),
    ]:
        with pytest.raises(ValueError, match=error):
            with open_run(_write(tmp_path, *rows), retriever="retrieve"):
                pytest.fail("accepted incomplete or ambiguous trace")


def test_multiple_calls_and_integer_boundaries(tmp_path: Path) -> None:
    trace = _trace()
    spans = trace["data"]["spans"]
    second = deepcopy(spans[0])
    second["attributes"]["mlflow.spanInputs"] = json.dumps(
        {"query_id": "empty", "cutoff": -(2**63)}
    )
    second["attributes"]["mlflow.spanOutputs"] = "[]"
    spans.append(second)
    with pytest.raises(ValueError, match="duplicate"):
        with open_run(_write(tmp_path, trace), retriever="retrieve"):
            pytest.fail("accepted a reused span ID")
    second["span_id"] = "AAAAAAAAAAM="
    spans[0]["attributes"]["mlflow.spanOutputs"] = json.dumps(
        [{"id": "guide", "metadata": {"revision": 2**64 - 1}}]
    )
    with open_run(_write(tmp_path, trace), retriever="retrieve") as run:
        assert set(run.observed) == {"empty", "q"}
        assert run.observed["empty"].hits == ()
        assert run.observed["empty"].cutoff == -(2**63)
        assert run.observed["q"].hits == (Reference("guide", 2**64 - 1),)


def test_candidates_must_belong_to_the_same_retrieval(tmp_path: Path) -> None:
    trace = _trace()
    span = deepcopy(trace["data"]["spans"][0])
    span.update(name="search", span_id="AAAAAAAAAAM=")
    trace["data"]["spans"].append(span)
    span["attributes"]["mlflow.spanInputs"] = '{"query_id":"q","cutoff":4}'
    with pytest.raises(ValueError, match="cutoffs differ"):
        with open_run(_write(tmp_path, trace), retriever="retrieve", candidate_span="search"):
            pytest.fail("accepted candidate span with a different cutoff")
    index = VectorIndex([Document("guide", 1, 2, [1])], dimension=1)
    with open_run(_write(tmp_path, trace), retriever="retrieve") as run:
        call = run.observed["q"]
        for other in [call, replace(call, trace_id="tr-" + "2".zfill(32))]:
            with pytest.raises(ValueError, match="differ"):
                replay(
                    index,
                    [Query("q", 3, [1])],
                    observed=run.observed,
                    candidates={"q": other},
                )


@pytest.mark.parametrize(
    "extra",
    [
        ["--mlflow", "file"],
        ["--retriever", "retrieve"],
        ["--run", "run", "--mlflow", "file", "--retriever", "retrieve"],
        [
            "--mlflow",
            "file",
            "--retriever",
            "retrieve",
            "--candidate-span",
            "search",
            "--candidates",
            "run",
        ],
    ],
)
def test_invalid_sources(extra: list[str]) -> None:
    result = _cli(DEMO / "documents.jsonl", DEMO / "queries.jsonl", *extra)
    assert result.returncode == 2 and "usage:" in result.stderr


def test_missing_last_query_never_publishes_a_prefix(tmp_path: Path) -> None:
    traces = (DEMO / "traces.jsonl").read_text().splitlines()
    path = _write(tmp_path, *[json.loads(t) for t in traces[1:]])
    output = tmp_path / "report.jsonl"
    result = _cli(
        DEMO / "documents.jsonl",
        DEMO / "queries.jsonl",
        "--batch-size",
        1,
        "--mlflow",
        path,
        "--retriever",
        "retrieve",
        "--jsonl",
        output,
    )
    assert result.returncode == 2 and "missing observed results for 'q3'" in result.stderr
    assert not result.stdout and list(tmp_path.iterdir()) == [path]
