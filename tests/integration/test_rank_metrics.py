"""A tied first hit can hide the loss of a second relevant document."""

from __future__ import annotations

import base64
import json
import math
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest
from revision_index._cli import read_documents
from revision_index.compare import iter_compare, summarize_changes
from revision_index.disk import DiskIndex
from revision_index.polars import comparison_frame
from revision_index.replay import Query, Readiness, Reference
from revision_index.retrieval import Document, VectorIndex

DEMO = Path(__file__).resolve().parents[2] / "examples" / "retrieval"


def _cli(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "revision_index.compare_cli", *map(str, args)],
        text=True,
        capture_output=True,
        check=False,
    )


def _panel(root: Path) -> list[object]:
    with (root / "docs").open("w") as docs:
        for value, key in enumerate("dcba", 1):
            print(
                json.dumps(dict(id=key, vector=[value], revision=1, available_at=0)),
                file=docs,
            )
    (root / "queries").write_text(
        '{"id":"miss","vector":[1],"cutoff":0,"relevant":["d"]}\n'
        '{"id":"tie","vector":[1],"cutoff":0,"relevant":["a","c"]}\n'
        '{"id":"unjudged","vector":[1],"cutoff":0,"relevant":["absent"]}\n'
    )
    for name, ranking in [
        ("left", "ac"),
        ("right", "ad"),
        ("pool", "abcd"),
        ("missed", "abd"),
    ]:
        hits = [dict(id=key, revision=1) for key in ranking]
        (root / name).write_text(
            json.dumps(dict(id="tie", hits=hits))
            + '\n{"id":"unjudged","hits":[]}\n{"id":"miss","hits":[]}\n'
        )
    return [
        root / "docs",
        root / "queries",
        "-k",
        2,
        "--baseline",
        root / "left",
        "--challenger",
        root / "right",
    ]


def test_full_panel_recall_and_ndcg_show_a_loss_despite_a_tie(tmp_path: Path) -> None:
    args = _panel(tmp_path)
    original = _cli(*args)
    assert original.returncode == 0, original.stderr
    totals = json.loads(original.stdout)
    assert totals["published"]["before"] == totals["published"]["after"] == 1
    assert totals["target_losses"] == totals["target_demotions"] == 0
    assert "metrics" not in totals

    page = tmp_path / "review.html"
    rows = tmp_path / "rows"
    result = _cli(
        *args,
        "--baseline-candidates",
        tmp_path / "pool",
        "--challenger-candidates",
        tmp_path / "pool",
        "--html",
        page,
        "--html-limit",
        1,
        "--jsonl",
        rows,
        "--max-ndcg-drop",
        0,
    )
    assert result.returncode == 1, result.stderr
    output = json.loads(result.stdout)
    assert output["failures"] == ["max_ndcg_drop"]
    m = output["metrics"]
    assert m["judged_queries"] == 2 and m["k"] == 2
    assert m["baseline"]["recall"] == m["baseline"]["ndcg"] == 0.5
    assert m["challenger"]["recall"] == 0.25
    assert m["baseline"]["mrr"] == m["challenger"]["mrr"] == 0.5
    assert m["challenger"]["ndcg"] == pytest.approx(0.5 / (1 + 1 / math.log2(3)))
    assert m["challenger"]["candidate_recall"] == 0.5
    assert m["regressions"] == dict(recall=1, ndcg=1, mrr=0, candidate_recall=0)
    assert m["lost_labels"] == dict(
        documents=1,
        queries=1,
        same_first_rank_queries=1,
        missing_from_pool=0,
        dropped_from_pool=1,
    )
    assert m["baseline"]["latency_ns"] == dict(queries=0, p50=None, p95=None, p99=None)
    miss, tie, unjudged = map(json.loads, rows.read_bytes().splitlines())
    assert "metrics" not in unjudged["baseline"]
    assert miss["challenger"]["metrics"]["ndcg"] == 0
    assert tie["challenger"]["metrics"]["candidate_targets"] == [
        {"id": "a", "rank": 1},
        {"id": "c", "rank": 3},
    ]
    found = re.search(r'id="comparison">(.*?)</script>', page.read_text())
    assert found
    report = json.loads(found[1])
    assert report["summary"]["metrics"] == m
    assert report["queries"] == [tie]

    # Only the candidate pool changes. Both final rankings are identical to the first trial.
    missing = _cli(
        *args,
        "--baseline-candidates",
        tmp_path / "pool",
        "--challenger-candidates",
        tmp_path / "missed",
        "--metrics",
    )
    assert missing.returncode == 0, missing.stderr
    updated = json.loads(missing.stdout)["metrics"]
    assert updated["regressions"]["candidate_recall"] == 1
    assert updated["lost_labels"]["missing_from_pool"] == 1
    assert updated["lost_labels"]["dropped_from_pool"] == 0
    assert updated["challenger"]["candidate_recall"] == 0.25


def test_stale_hits_occupy_ranks_and_only_visible_positives_count() -> None:
    docs = [
        Document("a", 1, 0, [4]),
        Document("a", 2, 1, [4]),
        Document("b", 1, 0, [3]),
        Document("c", 1, 0, [2]),
        Document("future", 1, 2, [1]),
    ]
    old, a, b = Reference("a", 1), Reference("a", 2), Reference("b", 1)
    (row,) = iter_compare(
        VectorIndex(docs, dimension=1),
        [Query("q", 1, [1], relevant=["a", "b", "c", "future"])],
        k=2,
        baseline={"q": [old, a]},
        baseline_candidates={"q": [old, b, a]},
        challenger={"q": [b]},
        metrics=True,
    )
    left, right = row["baseline"]["metrics"], row["challenger"]["metrics"]
    assert left["recall"] == right["recall"] == 1 / 3
    assert left["candidate_recall"] == 2 / 3
    assert left["candidate_targets"] == [{"id": "b", "rank": 2}, {"id": "a", "rank": 3}]
    assert right["candidate_recall"] is None and "candidate_targets" not in right
    assert left["reciprocal_rank"] == 0.5
    assert right["reciprocal_rank"] == 1
    assert left["ndcg"] == pytest.approx(1 / (1 + math.log2(3)))
    assert right["ndcg"] == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_inclusive_thresholds_and_undefined_measurements(tmp_path: Path) -> None:
    args = _panel(tmp_path)
    result = _cli(*args, "--metrics")
    m = json.loads(result.stdout)["metrics"]
    assert m["baseline"]["candidate_recall"] is m["regressions"]["candidate_recall"] is None
    drop = Decimal("0.5") - Decimal(str(m["challenger"]["ndcg"]))
    assert _cli(*args, "--max-ndcg-drop", drop).returncode == 0
    assert _cli(*args, "--max-ndcg-drop", drop - Decimal("1e-20")).returncode == 1
    queries = tmp_path / "queries"
    queries.write_text(queries.read_text().replace('"cutoff":0', '"cutoff":-1'))
    metrics = json.loads(_cli(*args, "--metrics").stdout)["metrics"]
    assert metrics["judged_queries"] == 0 and metrics["challenger"]["ndcg"] is None
    for flag, value in [
        ("--max-ndcg-drop", 1),
        ("--max-p95-ms", 50),
        ("--max-p95-ms", "NaN"),
        ("--max-p95-ms", "-1"),
    ]:
        path = tmp_path / "must-not-publish"
        error = _cli(*args, flag, value, "--jsonl", path)
        assert error.returncode == 2 and not error.stdout and not path.exists()


def test_paired_timings_use_all_queries_and_preserve_integer_nanoseconds(
    tmp_path: Path,
) -> None:
    # Vary the two clocks in a real trace, including an outlier above float precision.
    trace = json.loads((DEMO / "traces.jsonl").read_bytes().splitlines()[0])
    with (tmp_path / "queries").open("w") as roster:
        for i in range(1, 21):
            print(json.dumps(dict(id=str(i), cutoff=6, vector=[1, 0])), file=roster)
    for side, scale in [("left", 2), ("right", 1)]:
        with (tmp_path / side).open("w") as stream:
            for i in reversed(range(1, 21)):
                trace_id = f"tr-{i:032x}"
                trace["info"]["trace_id"] = trace_id
                for span in trace["data"]["spans"]:
                    span["trace_id"] = base64.b64encode(i.to_bytes(16)).decode()
                    attrs = span["attributes"]
                    attrs["mlflow.traceRequestId"] = json.dumps(trace_id)
                    attrs["mlflow.spanInputs"] = json.dumps(dict(query_id=str(i), cutoff=6))
                    duration = scale * i * 1000000 + 1 if i < 20 else 2**53 + 1
                    if span["name"] == "search":
                        duration = i * 10
                    span["start_time_unix_nano"] = 1
                    span["end_time_unix_nano"] = 1 + duration
                print(json.dumps(trace), file=stream)
    args = [
        DEMO / "documents.jsonl",
        tmp_path / "queries",
        "--baseline",
        tmp_path / "left",
        "--challenger",
        tmp_path / "right",
        "--retriever",
        "retrieve",
        "--candidate-span",
        "search",
        "--max-p95-ms",
    ]
    passed = _cli(*args, "19.000001")
    assert passed.returncode == 0, passed.stderr
    metrics = json.loads(passed.stdout)["metrics"]
    assert metrics["judged_queries"] == 0
    assert metrics["baseline"]["latency_ns"]["p95"] == 38000001
    assert metrics["challenger"]["latency_ns"] == dict(
        queries=20, p50=10000001, p95=19000001, p99=2**53 + 1
    )
    assert metrics["challenger"]["candidate_latency_ns"] == dict(
        queries=20, p50=100, p95=190, p99=200
    )
    slower = _cli(*args, "19.00000099999999999999999999999")
    assert slower.returncode == 1
    assert json.loads(slower.stdout)["failures"] == ["max_p95_ms"]


def test_swapping_two_relevant_hits_preserves_scores_but_exposes_the_lost_id(
    tmp_path: Path,
) -> None:
    args = _panel(tmp_path)
    queries = tmp_path / "queries"
    queries.write_text(queries.read_text().replace('["a","c"]', '["a","c","d"]'))
    rows = tmp_path / "changes"
    run = _cli(*args, "--metrics", "--jsonl", rows)
    assert run.returncode == 0, run.stderr
    m = json.loads(run.stdout)["metrics"]
    assert m["baseline"] == m["challenger"]
    assert m["lost_labels"] == dict(
        documents=1,
        queries=1,
        same_first_rank_queries=1,
        missing_from_pool=None,
        dropped_from_pool=None,
    )
    assert json.loads(rows.read_text().splitlines()[1])["lost_labels"] == ["c"]


def test_judged_only_preserves_logged_metrics_and_skips_overlap(tmp_path: Path) -> None:
    archive = tmp_path / "history.ri"
    with DiskIndex.build(
        archive, read_documents(DEMO / "documents.jsonl", parquet=False), dimension=2
    ):
        pass
    args = [
        archive,
        DEMO / "queries.jsonl",
        "-k",
        2,
        "--archive",
        "--verify",
        "--baseline",
        DEMO / "traces.jsonl",
        "--challenger",
        DEMO / "traces.jsonl",
        "--retriever",
        "retrieve",
        "--candidate-span",
        "search",
        "--readiness",
        DEMO / "ready.jsonl",
        "--max-p95-ms",
        1,
    ]
    page = tmp_path / "review.html"
    full = _cli(*args, "--jsonl", tmp_path / "full")
    fast = _cli(
        *args,
        "--judged-only",
        "--jsonl",
        tmp_path / "fast",
        "--by-snapshot",
        tmp_path / "snapshots",
        "--html",
        page,
        "--html-limit",
        1,
    )
    assert full.returncode == fast.returncode == 1, fast.stderr
    expected = json.loads(full.stdout)
    del expected["published"], expected["searchable"]
    assert expected["failures"] == ["max_p95_ms"]
    assert json.loads(fast.stdout) == expected
    rows = list(map(json.loads, (tmp_path / "fast").read_bytes().splitlines()))
    for row, original in zip(
        rows, (tmp_path / "full").read_bytes().splitlines(), strict=True
    ):
        data = json.loads(original)
        del data["published"], data["searchable"]
        assert row == data
    groups = list(map(json.loads, (tmp_path / "snapshots").read_bytes().splitlines()))
    assert len(groups) == 3
    for group in groups:
        assert "published" not in group and "searchable" not in group
        assert group["queries"] == 1
    frame = comparison_frame(rows)
    assert (
        frame["published_after"].null_count() == frame["searchable_before"].null_count() == 3
    )
    found = re.search(r'id="comparison">(.*?)</script>', page.read_text())
    assert found
    report = json.loads(found[1])
    assert len(report["queries"]) == 1
    assert dict(**report["summary"], failures=report["failures"]) == expected

    # Even though scoring needs only metadata, explicit verification checks payloads too.
    with closing(sqlite3.connect(archive)) as db, db:
        db.execute("UPDATE payload SET vec=zeroblob(length(vec))")
    assert _cli(*args, "--judged-only").returncode == 2


def test_judged_only_checks_lineage_without_requesting_a_ranking() -> None:
    index = VectorIndex(
        [
            Document("a", 1, 0, [1]),
            Document("a", 2, 2, [1]),
            Document("b", 1, 0, [1]),
            Document("b", 2, 1, None),
        ],
        dimension=1,
    )
    queries = [Query("q", 2, [1], relevant=["a", "b"])]
    left = {"q": [Reference("a", 2)]}
    right = {"q": [Reference("a", 1), Reference("b", 1)]}
    with patch("revision_index.replay._batch", side_effect=AssertionError("ran search")):
        (row,) = iter_compare(
            index, queries, baseline=left, challenger=right, judged_only=True
        )
    assert row["eligible"] == ["a"]
    assert row["lost_labels"] == ["a"]
    assert [h["status"] for h in row["challenger"]["observed"]] == ["superseded", "deleted"]
    assert summarize_changes([row])["challenger_invalid"] == 2
    (full,) = iter_compare(index, queries, baseline=left, challenger=right)
    with pytest.raises(ValueError, match="reference ranking"):
        summarize_changes([row, full])

    with pytest.raises(ValueError, match="pending vector"):
        list(
            iter_compare(
                index,
                queries,
                baseline=left,
                challenger=right,
                judged_only=True,
                readiness=[Readiness("a", 1, 0), Readiness("a", 2, 3), Readiness("b", 1, 0)],
            )
        )
    with pytest.raises(ValueError, match="outside candidate pool"):
        list(
            iter_compare(
                index,
                queries,
                baseline=left,
                challenger=right,
                judged_only=True,
                baseline_candidates={"q": []},
            )
        )


def test_judged_only_fails_closed_on_missing_judgments_or_incompatible_gates(
    tmp_path: Path,
) -> None:
    args = [*_panel(tmp_path), "--judged-only", "--by-snapshot", tmp_path / "slices"]
    for gate in [
        "--max-regressions",
        "--max-recall-drop",
        "--max-snapshot-drop",
        "--max-searchable-drop",
        "--max-searchable-regressions",
    ]:
        result = _cli(*args, gate, 0)
        assert result.returncode == 2 and "incompatible" in result.stderr
    queries = tmp_path / "queries"
    queries.write_text(queries.read_text().replace('"cutoff":0', '"cutoff":-1'))
    result = _cli(*args, "--jsonl", tmp_path / "rows")
    assert result.returncode == 2 and "live relevant document" in result.stderr
    assert (
        not result.stdout
        and not (tmp_path / "slices").exists()
        and not (tmp_path / "rows").exists()
    )


def test_judged_only_rejects_late_coverage_errors_before_publishing(tmp_path: Path) -> None:
    args = [*_panel(tmp_path), "--judged-only", "--jsonl", tmp_path / "changes"]
    with (tmp_path / "right").open("a") as stream:
        print('{"id":"extra","hits":[]}', file=stream)
    result = _cli(*args)
    assert result.returncode == 2 and "unexpected query id" in result.stderr
    assert not result.stdout and not (tmp_path / "changes").exists()


@pytest.mark.parametrize("vector", ["[1,2]", "[1e99]", "[NaN]"])
def test_judged_only_validates_even_unjudged_query_vectors(
    tmp_path: Path, vector: str
) -> None:
    args = _panel(tmp_path)
    queries = tmp_path / "queries"
    queries.write_text(
        queries.read_text().replace(
            '"unjudged","vector":[1]', f'"unjudged","vector":{vector}'
        )
    )
    result = _cli(*args, "--batch-size", 1, "--judged-only", "--jsonl", tmp_path / "rows")
    assert result.returncode == 2 and "unjudged" in result.stderr
    assert not result.stdout and not (tmp_path / "rows").exists()


def test_same_candidates_distinguishes_recovery_from_lost_promotion() -> None:
    keys = "abcdefg"
    index = VectorIndex([Document(x, 1, 0, [1]) for x in keys], dimension=1)
    question = Query("q", 0, [1], relevant=list(keys))

    def run(seq: str) -> dict[str, list[Reference]]:
        return {"q": [Reference(x, 1) for x in seq]}

    (row,) = iter_compare(
        index,
        [question],
        k=4,
        baseline=run("bdef"),
        challenger=run("adfg"),
        baseline_candidates=run(keys),
        challenger_candidates=run(keys),
        same_candidates=True,
    )
    assert row["reranking"] == {
        "recovered": ["a"],
        "newly_dropped": ["b"],
        "still_dropped": ["c"],
        "lost_promotions": ["e"],
        "retained_promotions": ["f"],
        "new_promotions": ["g"],
    }
    assert row["lost_labels"] == ["b", "e"]
    assert row["baseline"]["metrics"]["recall"] == row["challenger"]["metrics"]["recall"]


def test_same_candidates_cli_validates_entire_order_before_output(tmp_path: Path) -> None:
    args = [*_panel(tmp_path), "--judged-only", "--same-candidates"]
    assert _cli(*args).returncode == 2
    args.extend(["--baseline-candidates", tmp_path / "pool", "--challenger-candidates"])
    result = _cli(*args, tmp_path / "pool")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["metrics"]["reranking"] == {
        "recovered": 0,
        "still_dropped": 0,
        "newly_dropped": 0,
        "lost_promotions": 1,
        "retained_promotions": 0,
        "new_promotions": 0,
    }
    rows = list(map(json.loads, (tmp_path / "pool").read_bytes().splitlines()))
    changed = tmp_path / "changed"
    out = tmp_path / "out"
    # Swapping only non-targets preserves even the exact relevant ranks.
    hits = rows[0]["hits"]
    hits[1], hits[3] = hits[3], hits[1]
    changed.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = _cli(*args, changed, "--jsonl", out)
    assert result.returncode == 2 and "ordered candidates differ" in result.stderr
    assert not out.exists()


def test_same_candidates_checks_revisions_even_on_unjudged_queries() -> None:
    old, current = Reference("a", 1), Reference("a", 2)
    index = VectorIndex([Document("a", 1, 0, [1]), Document("a", 2, 1, [1])], dimension=1)
    with pytest.raises(ValueError, match="ordered candidates differ"):
        list(
            iter_compare(
                index,
                [Query("q", 1, [1])],
                baseline={"q": []},
                challenger={"q": []},
                baseline_candidates={"q": [old]},
                challenger_candidates={"q": [current]},
                same_candidates=True,
            )
        )
