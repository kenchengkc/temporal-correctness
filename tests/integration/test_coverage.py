"""Enumerate missing outcomes and check the saved panel's deliberate selection."""

import json
import subprocess
import sys
from itertools import combinations, product
from pathlib import Path

import pytest
from revision_index.replay import Query, Reference, replay
from revision_index.retrieval import Document, VectorIndex

from examples.sklearn_history.coverage import Call, measure
from examples.sklearn_history.report import load_report

CMD = [sys.executable, "-m", "examples.sklearn_history.coverage"]


def test_bounds_are_attainable_for_every_coverage_mask() -> None:
    index = VectorIndex(
        [
            Document("a", 1, 0, [1]),
            Document("b", 1, 1, [2]),
            Document("a", 2, 2, [3]),
        ],
        dimension=1,
    )
    queries = [Query(str(i), i, [1], snapshot="early" if i < 2 else "late") for i in range(3)]
    rows = replay(index, queries, k=2)["queries"]
    old, new, b = Reference("a", 1), Reference("a", 2), Reference("b", 1)
    expected = [{old}, {old, b}, {new, b}]
    outputs = [(), (new, b), (old, b)]  # Empty, future, stale.
    choices = [hits for n in range(3) for hits in combinations([old, new, b], n)]
    for covered in product([True, False], repeat=3):
        calls = [(str(i), i, outputs[i]) for i in reversed(range(3)) if covered[i]]
        scores = measure(rows, calls, 2)
        possibilities = [
            [hits] if seen else choices for seen, hits in zip(covered, outputs, strict=True)
        ]
        for name, indexes in [("early", [0, 1]), ("late", [2]), (None, [0, 1, 2])]:
            totals = [
                sum(hit in expected[i] for i in indexes for hit in completion[i])
                for completion in product(*possibilities)
            ]
            c = scores[name]
            assert (c.hits, c.max_hits) == (min(totals), max(totals))
            assert c.covered == sum(covered[i] for i in indexes)
            assert c.covered_targets == sum(len(expected[i]) for i in indexes if covered[i])
            assert c.targets == sum(len(expected[i]) for i in indexes)


def test_bad_calls_cannot_change_the_denominator() -> None:
    rows = load_report()["queries"]
    key, tick = rows[0]["id"], int(rows[0]["cutoff"])
    doc = Reference("d", 1)
    empty: Call = (key, tick, ())
    cases: list[list[Call]] = [
        [("unknown", tick, ())],
        [empty, empty],
        [(key, tick + 1, ())],
        [(key, tick, (doc, doc))],
        [(key, tick, tuple(Reference(str(i), 0) for i in range(6)))],
    ]
    for calls in cases:
        with pytest.raises(ValueError):
            measure(rows, calls, 5)


def test_demo_reports_full_and_selectively_missing_queries() -> None:
    output = subprocess.check_output(CMD, text=True)
    assert "| 1.7.2 | 30/30 | 115/150 | 115/150 | 115/150 |" in output
    assert "| 1.7.2 | 11/30 | 55/55 | 55/150 | 150/150 |" in output
    assert "| All | 191/210 | 955/955 | 955/1050 | 1050/1050 |" in output


def test_partial_export_never_imputes_saved_observations(tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[2] / "examples" / "retrieval" / "traces.jsonl"
    trace = json.loads(path.read_bytes().splitlines()[0])
    attrs = next(s["attributes"] for s in trace["data"]["spans"] if s["name"] == "retrieve")
    q = load_report()["queries"][0]
    attrs["mlflow.spanInputs"] = json.dumps({"query_id": q["id"], "cutoff": int(q["cutoff"])})
    attrs["mlflow.spanOutputs"] = "[]"
    export = tmp_path / "subset.jsonl"
    export.write_text(json.dumps(trace) + "\n", encoding="utf-8")
    output = subprocess.check_output(
        [*CMD, "--mlflow", str(export), "--retriever", "retrieve"], text=True
    )
    assert "| 1.1.3 | 1/30 | 0/5 | 0/150 | 145/150 |" in output
    assert "| 1.7.2 | 0/30 | — | 0/150 | 150/150 |" in output
    assert "| All | 1/210 | 0/5 | 0/1050 | 1045/1050 |" in output
