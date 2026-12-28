"""Fast checks on the published demo. Optional model inference is separate."""

import json
from pathlib import Path

from revision_index.replay import backfill, render_html, summarize

from examples.sklearn_history.corpus import sources
from examples.sklearn_history.report import load_report

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "examples/sklearn_history"


def test_published_report_matches_template_panel_and_measurements() -> None:
    data = load_report()
    page = render_html(data)
    raw = page.split('<script type="application/json" id="report">')[1].split("</script>")[0]
    assert json.loads(raw) == data
    assert '"vector":' not in raw
    results = json.loads((STUDY / "results.json").read_bytes())
    assert data["k"] == results["k"]
    counts = summarize(data)
    assert results["totals"].items() <= counts.items()
    assert counts["ready_hits"] == counts["observed_overlap"] == 1015
    assert counts["searchable_hits"] == counts["searchable_overlap"] == 1050
    assert counts["missed_hits"] == 0 and counts["pending_hits"] == 35
    assert list(backfill(data["queries"])) == data["backfill"]
    versions = sources()
    prompts = json.loads((STUDY / "questions.json").read_bytes())
    assert len(data["queries"]) == len(versions) * len(prompts)
    for source, counts in zip(versions, results["by_release"], strict=True):
        part = data.copy()
        part["queries"] = [q for q in data["queries"] if q["snapshot"] == source.version]
        assert counts.items() <= {"version": source.version, **summarize(part)}.items()
        for row, prompt in zip(part["queries"], prompts, strict=True):
            assert row["id"] == f"{prompt['id']}@{source.version}"
            assert row["text"] == prompt["text"] and row["relevant"] == prompt["relevant"]
            assert row["cutoff"] == str(source.available_at)
            assert len(row["as_of"]) == data["k"]
            for hit in row["as_of"]:
                assert hit["status"] == "visible"
                assert hit["available_at"] is not None
                assert int(hit["available_at"]) <= source.available_at
    for q in data["queries"][-len(prompts) :]:
        for latest, hit in zip(q["latest"], q["as_of"], strict=True):
            assert latest.items() <= hit.items()


def test_delayed_batch_matches_searchable_rankings() -> None:
    # The delayed index resolves all current metadata and withholds the
    # last release's vectors. Removing those hits from a reference top five
    # must leave an ordered prefix, irrespective of what fills the tail.
    report = load_report()
    releases = sources()
    late_tick = releases[-1].available_at
    trace = [json.loads(x) for x in (STUDY / "delayed.jsonl").read_bytes().splitlines()]
    groups = [json.loads(x) for x in (STUDY / "periods.jsonl").read_bytes().splitlines()]
    for q, t in zip(report["queries"], trace, strict=True):
        assert t["id"] == q["id"]
        expected = [
            (h["id"], int(h["revision"]))
            for h in q["as_of"]
            if h["available_at"] != str(late_tick)
        ]
        got = [(h["id"], h["revision"]) for h in t["hits"]]
        assert got == [(h["id"], int(h["revision"])) for h in q["observed"]]
        assert got == [(h["id"], int(h["revision"])) for h in q["searchable"]]
        assert all(h["outcome"] == "retrieved" for h in q["searchable"])
        assert all(h["status"] == "visible" for h in q["observed"])
        assert len(set(got)) == len(got) == report["k"]
        assert got[: len(expected)] == expected
        assert all(1 <= revision < len(releases) for _, revision in got)
    for source, group in zip(releases, groups, strict=True):
        tick = str(source.available_at)
        assert group["first"] == group["last"] == tick
        part = report.copy()
        part["queries"] = [q for q in report["queries"] if q["cutoff"] == tick]
        counts = group["counts"]
        assert counts.items() <= summarize(part).items()
        assert group["observed_status"]["visible"] == counts["observed_hits"] == 150
        assert counts["observed_invalid"] == 0
        assert counts["observed_overlap"] == sum(
            h["available_at"] != str(late_tick) for q in part["queries"] for h in q["as_of"]
        )
    assert sum(b["counts"]["observed_overlap"] for b in groups) == 1015
    assert groups[-1]["counts"]["observed_overlap"] == 115
    assert groups[-1]["counts"]["searchable_overlap"] == 150


def test_last_release_repair_budgets() -> None:
    report = load_report("1.7.2")
    counts = summarize(report)
    assert (counts["queries"], counts["ready_hits"], counts["as_of_hits"]) == (30, 115, 150)
    assert sum(q["stages"]["pending_hits"] > 0 for q in report["queries"]) == 19
    for row in report["queries"]:
        for h in row["as_of"]:
            pending = h["revision"] == "7"
            assert (h["ready_at"] is None) == pending
            assert h["outcome"] == ("pending" if pending else "retrieved")
    plan = report["backfill"]
    assert len(plan) == 22
    assert [plan[i - 1]["ceiling_hits"] for i in (4, 14, 15, 22)] == [128, 142, 143, 150]
    assert load_report("1.1.3")["backfill"] == []
