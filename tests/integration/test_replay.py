"""Exercise the public evaluator, trace gate and portable report."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from revision_index import replay_cli
from revision_index.replay import Query, Reference, render_html, replay, summarize
from revision_index.retrieval import MAX_TICK, MIN_TICK, Document, VectorIndex

DEMO = Path(__file__).resolve().parents[2] / "examples" / "retrieval"


def test_audit_forward_sweep_and_eligibility() -> None:
    index = VectorIndex(
        [
            Document("a", 9, 4, [3]),
            Document("a", 1, 0, [7]),
            Document("a", 10, None, [50]),
            Document("a", 8, 5, None),
            Document("b", 2, 3, None),
            Document("b", 0, 0, [2]),
            Document("b", 1, 3, [6]),
            Document("c", 1, 6, [1]),
        ],
        dimension=1,
    )
    run = {
        "q": [
            Reference("a", 1),
            Reference("a", 9),
            Reference("b", 0),
            Reference("b", 2),
            Reference("a", 10),
            Reference("missing", 0),
            Reference("c", 1),
        ]
    }
    report = replay(index, [Query("q", 5, [1], relevant=["a", "b", "c"])], observed=run, k=7)
    q = report["queries"][0]
    assert [r["status"] for r in q["observed"]] == [
        "superseded",
        "visible",
        "deleted",
        "deleted",
        "unknown",
        "unknown",
        "future",
    ]
    assert q["eligible"] == ["a"]
    assert q["filtered"] == q["as_of"]
    totals = summarize(report)
    assert totals["observed_overlap"] == totals["observed_target_hits"] == 1
    assert totals["observed_invalid"] == 6
    assert totals["observed_unknown"] == 2
    assert totals["latest_invalid"] == 1


def test_valid_latest_hit_displaces_the_historical_winner() -> None:
    index = VectorIndex(
        [Document("a", 1, 0, [100]), Document("a", 2, 2, [0]), Document("b", 1, 0, [50])],
        dimension=1,
    )
    counts = summarize(replay(index, [Query("q", 1, [1], relevant=["a"])], k=1))
    assert counts["latest_changed_rankings"] == 1
    assert counts["latest_queries_with_invalid_hits"] == counts["filtered_overlap"] == 0
    assert counts["filtered_hits"] == counts["as_of_target_hits"] == 1


def test_different_revisions_of_one_id_never_get_overlap_credit() -> None:
    index = VectorIndex([Document("x", 1, 1, [1]), Document("x", 2, 2, [1])], dimension=1)
    data = replay(index, [Query("q", 1, [1])], observed={"q": [Reference("x", 2)]})
    counts = summarize(data)
    assert counts["latest_id_overlap"] == 1
    assert counts["filtered_overlap"] == counts["observed_overlap"] == 0
    assert counts["latest_invalid"] == counts["observed_invalid"] == 1


def test_empty_inventory_and_missing_eligible_labels() -> None:
    index = VectorIndex([], dimension=2)
    data = replay(index, [Query("q", 0, [0, 0], relevant=["x"])], observed={"q": []})
    assert data["queries"][0]["visible"] == 0
    assert summarize(data)["eligible_queries"] == 0
    assert summarize(data)["observed_hits"] == 0


def test_data_stays_inert_and_large_integers_survive_html() -> None:
    key = "</ScRiPt><img src=x onerror=alert(1)>&\u2028"
    version = 2**64 - 1
    index = VectorIndex([Document(key, version, MIN_TICK, [0.123456789])], dimension=1)
    report = replay(index, [Query("q", MAX_TICK, [1], text=key)], title=key)
    html = render_html(report)
    assert key not in html and "__REPORT_JSON__" not in html
    assert "0.123456789" not in html
    raw = html.split('id="report"', 1)[1].split(">", 1)[1].split("</script>", 1)[0]
    assert json.loads(raw) == report
    result = report["queries"][0]
    assert result["cutoff"] == str(MAX_TICK)
    assert result["as_of"][0]["revision"] == str(version)
    assert result["as_of"][0]["available_at"] == str(MIN_TICK)


@pytest.mark.parametrize(
    "refs",
    [
        {},
        {"other": []},
        {"q": [], "extra": []},
        {"q": ["x"]},
        {"q": [Reference("A", 1), Reference("A", 1)]},
        {"q": [Reference("A", 1), Reference("B", 2), Reference("C", 1)]},
        {"q": [Reference("", 0)]},
        {"q": [Reference("A", True)]},
    ],
)
def test_reject_misaligned_or_ambiguous_runs(refs: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        replay(VectorIndex([], dimension=1), [Query("q", 1, [0])], observed=refs, k=2)


def test_invalid_queries() -> None:
    index = VectorIndex([], dimension=1)
    q = Query("q", 1, [0])
    for qs in [[], [q, q], [Query("q", 1, [0], relevant=["A", "A"])], [Query("", 1, [0])]]:
        with pytest.raises(ValueError):
            replay(index, qs)
    with pytest.raises(ValueError):
        replay(index, [q], k=0)


def _run(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "revision_index.replay_cli", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


def test_cli_trace_gate(tmp_path: Path) -> None:
    inputs: list[str | Path] = [DEMO / "documents.jsonl", DEMO / "queries.jsonl", "-k", "2"]
    page, output = tmp_path / "report.html", tmp_path / "report.json"
    args: list[str | Path] = [
        *inputs,
        "--run",
        DEMO / "run.jsonl",
        "--html",
        page,
        "--out",
        output,
    ]
    result = _run(*args, "--min-recall", "1")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["observed_overlap"] == 6
    assert page.read_text(encoding="utf-8") == render_html(json.loads(output.read_bytes()))
    assert _run(*args).returncode == 2  # never replace reports
    run = tmp_path / "trace"
    rows = (DEMO / "run.jsonl").read_text().splitlines()
    for hits, threshold, code in [
        ([{"id": "guide", "revision": 2}], 0, 1),  # future
        ([{"id": "unknown", "revision": 1}], 0, 1),  # unresolved
        ([], 0.6, 0),
        ([], 0.7, 1),
    ]:
        rows[0] = json.dumps({"id": "q1", "hits": hits})
        run.write_text("\n".join(rows))
        result = _run(*inputs, "--run", run, "--min-recall", str(threshold))
        assert result.returncode == code, result.stderr
        assert json.loads(result.stdout)["observed_overlap"] == 4
    assert _run(*inputs, "--min-recall", "1").returncode == 2
    assert _run(*inputs, "--run", run, "--min-recall", "nan").returncode == 2


def test_cli_no_partial_output_or_silent_overwrite(tmp_path: Path) -> None:
    inputs: list[str | Path] = [DEMO / "documents.jsonl", DEMO / "queries.jsonl"]
    page, output = tmp_path / "page", tmp_path / "data"
    for target in (page, output, tmp_path / "absent"):
        output.symlink_to(target)
        result = _run(*inputs, "--html", page, "--out", output)
        assert result.returncode == 2 and "Traceback" not in result.stderr
        assert not page.exists()
        output.unlink()
    assert _run(*inputs, "--html", page, "--out", page).returncode == 2
    assert not page.exists()


@pytest.mark.parametrize("replace_first", [True, False])
def test_publish_closed_reports_without_clobbering_concurrent_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replace_first: bool
) -> None:
    page, data = tmp_path / "page", tmp_path / "data"
    argv = [
        "revision-replay",
        str(DEMO / "documents.jsonl"),
        str(DEMO / "queries.jsonl"),
        "--html",
        str(page),
        "--out",
        str(data),
    ]
    link = os.link

    def concurrent_write(source: Path, path: Path) -> None:
        if path == page:
            assert not page.exists() and not data.exists()
            assert source.read_text().strip().endswith("</html>")
        else:
            assert path == data and page.exists()
            assert len(json.loads(source.read_text())["queries"]) == 3
            data.write_text("other writer")
            if replace_first:
                page.unlink()
                page.write_text("replacement")
        link(source, path)

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(os, "link", concurrent_write)
    with pytest.raises(SystemExit) as exc:
        replay_cli.main()
    assert exc.value.code == 2
    assert data.read_text() == "other writer"
    if replace_first:
        assert page.read_text() == "replacement"
    else:
        assert not page.exists()
    assert not list(tmp_path.glob(".revision-report-*"))


def test_cli_reject_duplicate_json_keys_and_empty_expected_recall(tmp_path: Path) -> None:
    docs = tmp_path / "empty"
    docs.write_text("")
    qs, run = tmp_path / "q", tmp_path / "r"
    qs.write_text('{"id":"q","cutoff":1,"cutoff":2,"vector":[0]}')
    assert "duplicate JSON key" in _run(docs, qs).stderr
    qs.write_text('{"id":"q","cutoff":1,"vector":[0]}')
    run.write_text('{"id":"q","hits":[]}')
    assert _run(docs, qs, "--run", run).returncode == 0
    assert _run(docs, qs, "--run", run, "--min-recall", "1").returncode == 2


def test_missing_run_entry_must_not_call_a_default_factory() -> None:
    observed: defaultdict[str, list[Reference]] = defaultdict(list)
    queries = [Query("q", 0, [0])]
    index = VectorIndex([], dimension=1)
    with pytest.raises(ValueError, match="missing observed"):
        replay(index, queries, observed=observed)
    assert not observed
    observed["q"] = []
    assert replay(index, queries, observed=observed)["queries"][0]["observed"] == []


def test_malformed_unicode_cannot_stand_in_for_unknown_id() -> None:
    index = VectorIndex([], dimension=1)
    malformed = "\ud800"
    with pytest.raises(ValueError):
        replay(index, [Query("q", 0, [1], relevant=[malformed])])
    with pytest.raises(ValueError):
        replay(index, [Query("q", 0, [1])], observed={"q": [Reference(malformed, 1)]})


def test_trace_duplicates_compare_the_document_and_revision_only() -> None:
    @dataclass(frozen=True)
    class Scored(Reference):
        score: float

    index = VectorIndex([Document("a", 1, 0, [1])], dimension=1)
    trace = {"q": [Scored("a", 1, 1.0), Scored("a", 1, 0.9)]}
    with pytest.raises(ValueError, match="duplicate observed"):
        replay(index, [Query("q", 0, [1])], observed=trace, k=2)
