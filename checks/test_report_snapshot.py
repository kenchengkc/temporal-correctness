"""Fast checks on the published demo. Optional model inference is separate."""

import json
from pathlib import Path

from revision_index.replay import Report, render_html, summarize

from examples.sklearn_history.corpus import sources

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "examples/sklearn_history"


def test_published_report_matches_template_panel_and_measurements() -> None:
    page = (ROOT / "docs/retrieval.html").read_text("utf-8")
    raw = page.split('<script type="application/json" id="report">')[1].split("</script>")[0]
    data: Report = json.loads(raw)
    assert render_html(data) == page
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
