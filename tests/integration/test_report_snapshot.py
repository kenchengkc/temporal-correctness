"""Fast checks on the published demo. Optional model inference is separate."""

import json
from pathlib import Path

from revision_index.replay import render_html, summarize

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
    assert summarize(data) == results["totals"]
    versions = sources()
    prompts = json.loads((STUDY / "questions.json").read_bytes())
    assert len(data["queries"]) == len(versions) * len(prompts)
    for source, counts in zip(versions, results["by_release"], strict=True):
        part = data.copy()
        part["queries"] = [q for q in data["queries"] if q["snapshot"] == source.version]
        assert {"version": source.version, **summarize(part)} == counts
        for row, prompt in zip(part["queries"], prompts, strict=True):
            assert row["id"] == f"{prompt['id']}@{source.version}"
            assert row["text"] == prompt["text"] and row["relevant"] == prompt["relevant"]
            assert row["cutoff"] == str(source.available_at)
            assert len(row["as_of"]) == data["k"]
            for hit in row["as_of"]:
                assert hit["status"] == "visible"
                assert hit["available_at"] is not None
                assert int(hit["available_at"]) <= source.available_at
    assert all(q["latest"] == q["as_of"] for q in data["queries"][-len(prompts) :])


def test_delayed_batch_matches_historical_ranking_prefixes() -> None:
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
        assert len(set(got)) == len(got) == report["k"]
        assert got[: len(expected)] == expected
        assert all(1 <= revision < len(releases) for _, revision in got)
    for source, group in zip(releases, groups, strict=True):
        tick = str(source.available_at)
        assert group["first"] == group["last"] == tick
        part = report.copy()
        part["queries"] = [q for q in report["queries"] if q["cutoff"] == tick]
        counts = group["counts"]
        assert summarize(part).items() <= counts.items()
        assert group["observed_status"]["visible"] == counts["observed_hits"] == 150
        assert counts["observed_invalid"] == 0
        assert counts["observed_overlap"] == sum(
            h["available_at"] != str(late_tick) for q in part["queries"] for h in q["as_of"]
        )
    assert sum(b["counts"]["observed_overlap"] for b in groups) == 1015
    assert groups[-1]["counts"]["observed_overlap"] == 115
