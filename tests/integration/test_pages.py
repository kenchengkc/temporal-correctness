"""Tie the home page to the demos, the saved run and the published tables."""

import csv
import json
import re
from pathlib import Path

import pytest
from revision_index.compare import summarize_changes

from examples.sklearn_history.report import load_report
from pages.build import build, embedded, facts
from pages.check import problems

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "examples/sklearn_history"


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("site")
    build(output)
    return output


def test_faiss_numbers_match_the_published_table_and_saved_counts() -> None:
    values = facts()
    table = (STUDY / "FAISS.md").read_text(encoding="utf-8")
    row = re.search(r"^\| 15 \| (\d+) \| (\d+) \|", table, re.M)
    assert row is not None
    assert (
        row.groups() == (values["faiss_repaired"], values["faiss_held_out"]) == ("143", "134")
    )

    last = json.loads((STUDY / "periods.jsonl").read_text("utf-8").splitlines()[-1])["counts"]
    for name, count in {
        "questions": last["queries"],
        "published": last["observed_overlap"],
        "total": last["as_of_hits"],
        "searchable": last["searchable_overlap"],
        "searchable_total": last["searchable_hits"],
        "late": last["pending_hits"],
    }.items():
        assert values[f"faiss_{name}"] == str(count)
    # Late embeddings explain every miss, and exact search missed nothing it could see.
    assert last["pending_hits"] == last["as_of_hits"] - last["observed_overlap"] == 35
    assert last["searchable_overlap"] == last["searchable_hits"] == 150
    assert f"withheld {values['faiss_held_back']}\n" in table
    assert values["faiss_all_queries"] == "210"


def test_each_dot_is_a_recorded_hit() -> None:
    dots = facts()["faiss_dots"]
    columns = re.findall(r"<span>(.*?)</span>", dots)
    assert len(columns) == 30 and all(column.count("<i") == 5 for column in columns)
    pattern = sorted(
        tuple("late" in dot for dot in re.findall(r"<i.*?>", c)) for c in columns
    )
    assert pattern == sorted(
        tuple(hit["outcome"] == "pending" for hit in q["as_of"])
        for q in load_report("1.7.2")["queries"]
    )
    assert dots.count("late") == 35 and dots.count("fix") == 143 - 115


def test_gdp_and_filing_figures_match_their_sources() -> None:
    values = facts()
    with (ROOT / "examples/vintages/gdp.csv").open(encoding="utf-8", newline="") as f:
        rows = {(r["quarter"], r["revision"]): r for r in csv.DictReader(f)}
    known, later = rows["2025Q1", "3"], rows["2025Q2", "3"]
    assert (values["gdp_known"], known["change_bp"]) == ("−0.5%", "-50")
    assert (values["gdp_later"], later["change_bp"]) == ("+3.8%", "380")
    assert later["published_at"].startswith("2025-09-25")
    assert (values["gdp_release"], values["gdp_weeks"]) == ("September 25", "10")

    filing = {
        k.removeprefix("filing_"): v for k, v in values.items() if k.startswith("filing")
    }
    assert (filing["first"], filing["second"], filing["gap"]) == (
        "16:47:28",
        "16:49:29",
        "121",
    )
    assert (filing["recorded"], filing["midnight"], filing["day_end"]) == (
        "September",
        "December",
        "March",
    )


def test_built_site_is_linked_and_labeled(site: Path) -> None:
    assert problems(site) == []
    home = (site / "index.html").read_text(encoding="utf-8")
    assert "{{" not in home
    demo = (ROOT / "docs/replay.html").read_text(encoding="utf-8")
    assert embedded(home, "releases") == embedded(demo, "snapshot")
    for page in (
        "gdp.html",
        "filings.html",
        "faiss.html",
        "rollout.html",
        "quora.html",
        "rerank.html",
        "claims.html",
    ):
        assert f'href="{page}"' in home


def test_citation_review_keeps_the_claim_fixed_when_the_source_changes(site: Path) -> None:
    page = (site / "claims.html").read_text(encoding="utf-8")
    assert "default-src 'none'" in page
    first, second, tax, purchase = embedded(page, "samples")
    assert first["question"] == second["question"]
    assert first["text"] == second["text"]
    assert first["expected"] == tax["expected"] == "unsupported"
    assert second["expected"] == purchase["expected"] == "supported"
    source, replacement = (row["citations"][0] for row in (first, second))
    assert source["accession_number"] == replacement["accession_number"]
    assert source["id"] != replacement["id"]
    assert "Kenvue" in source["text"]
    assert second["text"] == replacement["text"]
    assert "expense" in tax["text"] and "benefit" in tax["citations"][0]["text"]


def test_answer_review_keeps_the_answer_fixed_when_the_scope_changes(site: Path) -> None:
    page = (site / "claims.html").read_text(encoding="utf-8")
    overlap, separate = embedded(page, "answer-samples")
    assert overlap["answer"] == separate["answer"]
    assert "both" in overlap["question"] and "both" not in separate["question"]
    assert overlap["expected"] == "nonresponsive"
    assert separate["expected"] == "responsive"
    assert "citations" not in overlap and "citations" not in separate


def test_rollout_against_saved_exact_rankings(site: Path) -> None:
    report = embedded((site / "rollout.html").read_text(), "comparison")
    queries = report["queries"]
    summary = summarize_changes(queries)
    assert report["summary"] == summary
    assert report["failed_snapshots"] == {"count": 2, "examples": ["1.1.3", "1.7.2"]}
    assert report["failures"] == [
        "max_searchable_drop",
        "max_target_losses",
        "max_snapshot_drop",
    ]
    assert (summary["published"]["before"], summary["published"]["after"]) == (981, 983)
    assert (summary["searchable"]["before"], summary["searchable"]["after"]) == (1015, 1013)
    expected = {q["id"]: q for q in load_report()["queries"]}
    traces = set()
    losses = set()
    for row in queries:
        q = expected.pop(row["id"])
        assert all(row[k] == q[k] for k in ("cutoff", "snapshot", "eligible"))
        returned = []
        for name in ("baseline", "challenger"):
            side = row[name]
            traces.add(side["span"]["trace_id"])
            assert side["span"]["duration_ns"] == "1000000"
            assert all(h["status"] == "visible" for h in side["observed"])
            ranks = [
                i for i, hit in enumerate(side["observed"], 1) if hit["id"] in q["eligible"]
            ]
            assert side["target_rank"] == min(ranks, default=None)
            returned.append({(h["id"], h["revision"]) for h in side["observed"]})
        before, after = returned
        if row["baseline"]["target_rank"] and not row["challenger"]["target_rank"]:
            assert row["baseline"]["target_rank"] == 1
            losses.add(row["id"])
        for field, exact in (("published", q["as_of"]), ("searchable", q["searchable"])):
            targets = {(h["id"], h["revision"]) for h in exact}
            delta = row[field]
            assert delta["targets"] == len(targets) == 5
            assert delta["before"] == len(targets & before)
            assert delta["after"] == len(targets & after)
            assert {(h["id"], h["revision"]) for h in delta["lost"]} == targets & (
                before - after
            )
            assert {(h["id"], h["revision"]) for h in delta["gained"]} == targets & (
                after - before
            )
    assert not expected and len(traces) == 420
    assert losses == {"local-anomalies@" + v for v in ["1.1.3", "1.5.2", "1.6.1"]}


@pytest.mark.parametrize(
    ("page", "study", "failures"),
    [("quora.html", "quality.json", ["max_p95_ms"]), ("budget.html", "followup.json", [])],
)
def test_quora_rollout_and_label_evidence(
    site: Path, page: str, study: str, failures: list[str]
) -> None:
    report = embedded((site / page).read_text(), "comparison")
    saved = json.loads((ROOT / "examples/quora" / study).read_text())["comparison"]
    if page == "budget.html":  # Judged-only view skips exhaustive vector search.
        saved.pop("published")
    assert report["failures"] == saved.pop("failures") == failures
    assert report["limits"] == {"max_ndcg_drop": "0", "max_p95_ms": "10"}
    assert report["summary"] == saved
    assert saved["queries"] == saved["metrics"]["judged_queries"] == 10_000

    rows = report["queries"]
    assert len(rows) == len({row["id"] for row in rows}) == 500
    assert not re.search(r'"(?:text|query_text|page_content|passage)":', json.dumps(rows))
    for row in rows:
        labels = set(row["eligible"])
        returned = []
        for name in ("baseline", "challenger"):
            side = row[name]
            search, retrieve = side["candidate_span"], side["span"]
            assert search["trace_id"] == retrieve["trace_id"]
            assert 0 < int(search["duration_ns"]) <= int(retrieve["duration_ns"])
            hits = [h["id"] for h in side["observed"]]
            assert len(hits) == len(set(hits)) == 10
            relevant = [doc for doc in hits if doc in labels]
            assert side["target_rank"] == (hits.index(relevant[0]) + 1 if relevant else None)
            metrics = side["metrics"]
            assert metrics["recall"] == len(relevant) / len(labels)
            pool = metrics["candidate_targets"]
            ranks = [hit["rank"] for hit in pool]
            assert ranks == sorted(set(ranks)) and all(1 <= rank <= 50 for rank in ranks)
            assert set(relevant) <= {hit["id"] for hit in pool} <= labels
            assert metrics["candidate_recall"] == len(pool) / len(labels)
            if name == "baseline":
                assert [hit["id"] for hit in pool if hit["rank"] <= 10] == relevant
            returned.append(relevant)
        before, after = returned
        assert row["lost_labels"] == [doc for doc in before if doc not in after]


@pytest.mark.parametrize(
    ("page", "dataset", "queries"),
    [
        ("rerank", "quora", 10_000),
        ("forums", "cqadupstack", 13_145),
        ("retention", "quora", 10_000),
        ("retention-forums", "cqadupstack", 13_145),
    ],
)
def test_reranking_reports_match_the_independent_label_audit(
    site: Path, page: str, dataset: str, queries: int
) -> None:
    report = embedded((site / f"{page}.html").read_text(), "comparison")
    saved = json.loads((ROOT / "examples/quora/rerank-quality.json").read_bytes())
    policy = "reorder" if page.startswith("retention") else "guarded"
    audit = saved[dataset][f"jaccard-vs-{policy}"]
    metrics = report["summary"]["metrics"]
    assert report["failures"] == []
    assert metrics["judged_queries"] == audit["queries"] == queries
    assert metrics["reranking"] == audit["movements"]
    assert metrics["challenger"]["latency_ns"]["p95"] < 10_000_000
    for side in ("baseline", "challenger"):
        for name, score in audit[side].items():
            assert metrics[side][name] == pytest.approx(score)
    rows = report["queries"]
    assert len(rows) == len({row["id"] for row in rows}) == 500
    assert not re.search(r'"(?:text|query_text|page_content|passage)":', json.dumps(rows))
    for row in rows:
        before = row["baseline"]["metrics"]["candidate_targets"]
        assert row["challenger"]["metrics"]["candidate_targets"] == before
        dense = {h["id"] for h in before if h["rank"] <= 10}
        old, new = [
            set(row["eligible"]).intersection(h["id"] for h in row[side]["observed"])
            for side in ("baseline", "challenger")
        ]
        assert set(row["reranking"]["recovered"]) == (dense - old) & new
        assert set(row["reranking"]["newly_dropped"]) == (dense & old) - new


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        ('href="gdp.html"', 'href="gone.html"', "broken link"),
        ('href="#use"', 'href="#gone"', "broken link"),
        ("docs/retrieval.md", "docs/gone.md", "broken link"),
        ('aria-label="Decision date"', "", "no accessible name"),
        ("</main>", '<img src="https://example.com/a.png" alt=""></main>', "loads https"),
    ],
)
def test_checker_reports_a_broken_page(
    site: Path, tmp_path: Path, before: str, after: str, message: str
) -> None:
    for page in site.iterdir():
        (tmp_path / page.name).write_bytes(page.read_bytes())
    home = (site / "index.html").read_text(encoding="utf-8")
    assert before in home
    (tmp_path / "index.html").write_text(home.replace(before, after), encoding="utf-8")
    assert any(message in problem for problem in problems(tmp_path))
