"""Build the static site. Every number on the home page comes from a demo or saved run."""

import argparse
import gzip
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from revision_index.replay import Evidence, Result, _render, backfill, render_html, summarize

from examples.sklearn_history.report import load_report

ROOT = Path(__file__).resolve().parents[1]
DEMOS = {
    "gdp.html": ROOT / "docs/replay.html",
    "filings.html": ROOT / "examples/filing_clocks/replay.html",
    "claims.html": ROOT / "examples/filing_answers/review.html",
}
QUEUES = ROOT / "examples/sklearn_history/queues.json"
EASTERN = ZoneInfo("America/New_York")

# The demos open at these two instants.
GDP_DECISION = datetime(2025, 7, 15, 12, 30, tzinfo=UTC)
FILING_DECISION = datetime(2025, 2, 25, 16, 48, tzinfo=EASTERN)
RELEASE, REPAIRS = "1.7.2", 15

PAGES = {
    "index.html": "Home",
    "gdp.html": "GDP in hindsight",
    "filings.html": "Two filings, 121 seconds apart",
    "faiss.html": "Search that looks perfect",
    "rollout.html": "Compare two retrievers",
    "quora.html": "Quality and latency",
    "rerank.html": "Reranking losses",
    "claims.html": "Review citations",
}

STUDY_NOTE = """<p style="max-width:76ch;margin:0 0 20px">
We asked Faiss {faiss_questions} questions at each of seven scikit-learn releases, and held back
{faiss_held_back} embeddings from the last one. Select {faiss_release} to see the
{faiss_published} of {faiss_total} published hits it found, then move the slider to
{faiss_repairs} to restore the most useful ones.
<a style="color:inherit" href="https://github.com/kenchengkc/temporal-correctness/blob/main/examples/sklearn_history/FAISS.md">How
the experiment works</a></p>
"""

ROLLOUT_NOTE = """<p style="max-width:80ch;margin:0 0 20px">
Both indexes searched the same seven releases. The challenger found more published matches
overall, yet lost the first result for the local anomalies question on three releases.
Use the target losses filter to inspect all three. These are real Faiss rankings with
simulated MLflow trace IDs and times.
<a style="color:inherit" href="https://github.com/kenchengkc/temporal-correctness/blob/main/docs/compare.md">Run this check</a></p>
"""

QUORA_NOTE = """<p style="max-width:80ch;margin:0 0 20px">
Both retrievers searched 522,931 questions. The baseline scored every vector.
The challenger searched {probes} of 2,048 partitions and reranked 50 candidates using word overlap.
Choose <b>Same first rank, lost label</b> to find relevant documents that disappeared.</p>
<p style="margin:0 0 18px"><a href="{other}" style="color:inherit">See the {alternative}-partition run</a>
 · <a href="rerank.html" style="color:inherit">What happened to the 105 dropped results?</a>
 · <a style="color:inherit" href="https://github.com/kenchengkc/temporal-correctness/tree/main/examples/quora">How we measured it</a></p>
"""


def ranking_report(*, forums: bool, reorder: bool) -> tuple[str, str, str]:
    def name(stack: bool, preserve: bool) -> str:
        if preserve:
            return "retention-forums" if stack else "retention"
        return "forums" if stack else "rerank"

    page = name(forums, reorder)
    source = (
        "We searched titles within each of twelve Stack Exchange forums."
        if forums
        else "We replayed 10,000 Quora questions at 128 partitions."
    )
    detail = (
        "The challenger can only reorder the first ten. Choose <b>Lost promotion</b> "
        "to see which useful matches that restriction keeps out."
        if reorder
        else "The challenger discounted generic matches and required a margin to enter the top ten. "
        "Choose <b>Newly dropped from top 10</b> to see the remaining cost."
    )
    other = "Compare with Quora" if forums else "Test the same rule on twelve forums"
    switch = "Allow promotions" if reorder else "Keep the first ten"
    note = f"""<p style="max-width:80ch;margin:0 0 14px">
{source} Both rankers saw the same 50 candidates. The baseline rewarded shared words.
{detail} Choose <b>Back in the top 10</b> to see duplicates the baseline dropped and the
challenger recovered.</p>
<nav aria-label="Reranking studies" style="display:flex;flex-wrap:wrap;gap:10px 20px;margin:0 0 18px">
<a href="{name(forums, not reorder)}.html" style="color:inherit">{switch}</a>
<a href="{name(not forums, reorder)}.html" style="color:inherit">{other}</a>
<a href="budget.html" style="color:inherit">Original search</a>
<a style="color:inherit" href="https://github.com/kenchengkc/temporal-correctness/blob/main/examples/quora/RERANK.md">Method and repeat trials</a></nav>
"""
    return f"{page}.html", f"quora/{page}.json.gz", note


def embedded(page: str, element: str) -> Any:
    """Read the JSON that a demo page carries in a script element."""
    found = re.findall(rf'<script\b[^>]*\bid="{element}"[^>]*>(.*?)</script>', page, re.S)
    if len(found) != 1:
        raise ValueError(f"expected one #{element} script, found {len(found)}")
    return json.loads(found[0])


def percent(bp: int) -> str:
    return f"{bp / 100:+.1f}%".replace("-", "−")


def gdp(page: str) -> dict[str, str]:
    data = embedded(page, "snapshot")
    rows, dates = data["rows"], data["dates"]
    now = int(GDP_DECISION.timestamp())
    cap = [c for c in data["caps"] if c["end"] <= now][-1]
    known = rows[cap["picks"][sum(t <= now for t in dates)]]
    later = rows[cap["naive"]]
    release = datetime.fromtimestamp(later["at"], UTC)

    winners = []
    for i, t in enumerate(dates, 1):
        latest = [c for c in data["caps"] if c["end"] <= t][-1]
        row = rows[latest["picks"][i]]
        day = datetime.fromtimestamp(t, UTC)
        winners.append(f"{percent(row['bp'])} on {day:%b} {day.day}")
    return {
        "gdp_data": json.dumps(data, separators=(",", ":")).replace("<", r"\u003c"),
        "gdp_known": percent(known["bp"]),
        "gdp_later": percent(later["bp"]),
        "gdp_release": f"{release:%B} {release.day}",
        "gdp_weeks": str((later["at"] - now) // (7 * 86_400)),
        "gdp_start": str(now),
        "gdp_summary": ", ".join(winners),
    }


def filings(page: str) -> dict[str, str]:
    reports = [
        (r["quarter"], datetime.fromisoformat(r["released"]).astimezone(EASTERN))
        for r in embedded(page, "reports")
    ]
    now, today = FILING_DECISION, FILING_DECISION.date()
    start, stop = now.replace(minute=46), now.replace(minute=51)
    edges = [max(start, at) for _, at in reports] + [stop]
    bands = "".join(
        f'<span style="flex-grow:{(edges[i + 1] - edges[i]).seconds}">{quarter}</span>'
        for i, (quarter, _) in enumerate(reports)
    )
    first, second = (at for _, at in reports if at.date() == today)
    return {
        "filing_bands": bands,
        "filing_pin": f"{100 * (now - start) / (stop - start):g}%",
        "filing_clock": f"{now:%H:%M}",
        "filing_ticks": "".join(f"<span>16:{m}</span>" for m in range(46, 52)),
        "filing_gap": str((second - first).seconds),
        "filing_first": f"{first:%H:%M:%S}",
        "filing_second": f"{second:%H:%M:%S}",
        "filing_recorded": [q for q, at in reports if at <= now][-1],
        # Rounding to midnight admits every arrival that day. Day end admits none.
        "filing_midnight": [q for q, at in reports if at.date() <= today][-1],
        "filing_day_end": [q for q, at in reports if at.date() < today][-1],
    }


def faiss() -> dict[str, str]:
    report = load_report(RELEASE)
    queries, counts = report["queries"], summarize(report)

    def key(hit: Any) -> tuple[str, str]:
        return hit["id"], hit["revision"]

    def plan(panel: list[Result]) -> set[tuple[str, str]]:
        return {key(row) for row in list(backfill(panel))[:REPAIRS]}

    # Exact search returns a published hit as soon as its vector is indexed,
    # so a repair recovers exactly the pending hits it names.
    def found(query: Result, repairs: set[tuple[str, str]]) -> int:
        return sum(h["outcome"] == "retrieved" or key(h) in repairs for h in query["as_of"])

    repairs = plan(queries)

    def dot(hit: Evidence) -> str:
        if hit["outcome"] == "retrieved":
            return "<i></i>"
        return '<i class="late fix"></i>' if key(hit) in repairs else '<i class="late"></i>'

    def late(query: Result) -> int:
        return sum(h["outcome"] == "pending" for h in query["as_of"])

    columns = [
        f"<span>{''.join(map(dot, q['as_of']))}</span>" for q in sorted(queries, key=late)
    ]
    held_out = sum(
        found(q, plan(queries[:i] + queries[i + 1 :])) for i, q in enumerate(queries)
    )
    queues = json.loads(QUEUES.read_text(encoding="utf-8"))
    return {
        "faiss_release": RELEASE,
        "faiss_questions": str(counts["queries"]),
        "faiss_all_queries": str(len(load_report()["queries"])),
        "faiss_held_back": str(len(queues[RELEASE])),
        "faiss_searchable": str(counts["searchable_overlap"]),
        "faiss_searchable_total": str(counts["searchable_hits"]),
        "faiss_published": str(counts["observed_overlap"]),
        "faiss_total": str(counts["as_of_hits"]),
        "faiss_late": str(counts["pending_hits"]),
        "faiss_affected": str(sum(late(q) > 0 for q in queries)),
        "faiss_repairs": str(REPAIRS),
        "faiss_repaired": str(sum(found(q, repairs) for q in queries)),
        "faiss_held_out": str(held_out),
        "faiss_dots": "".join(columns),
    }


def facts() -> dict[str, str]:
    demos = {name: path.read_text(encoding="utf-8") for name, path in DEMOS.items()}
    return {**gdp(demos["gdp.html"]), **filings(demos["filings.html"]), **faiss()}


def replace_once(page: str, old: str, new: str) -> str:
    if page.count(old) != 1:
        raise ValueError(f"expected {old!r} once, found {page.count(old)}")
    return page.replace(old, new)


def connect(page: str, name: str) -> str:
    """Link a standalone demo to the rest of the site. The source file stays offline."""
    brand = re.search(r'<div class="brand">(.*?)</div>', page, re.S)
    if brand is None:
        raise ValueError(f"no brand in {name}")
    style = "display:flex;align-items:center;gap:inherit;font:inherit;color:inherit;text-decoration:none"
    page = replace_once(
        page,
        brand[0],
        f'<div class="brand"><a href="index.html" style="{style}">{brand[1].strip()}</a></div>',
    )
    links = "".join(
        f'<a href="{target}"{" aria-current=page" if target == name else ""}>{title}</a>'
        for target, title in PAGES.items()
    )
    nav = (
        "<style>.site-nav{display:flex;flex-wrap:wrap;gap:4px 24px;margin-top:28px;"
        "padding-top:12px;border-top:1px solid #aebeb5;font-size:15px}"
        ".site-nav a{color:inherit;padding:6px 0;text-underline-offset:3px}"
        ".site-nav [aria-current]{text-decoration:none;font-weight:600}</style>"
        f'<nav class="site-nav" aria-label="Revision Index">{links}</nav>\n'
    )
    return replace_once(page, "</main>", nav + "</main>")


def build(output: Path) -> None:
    values = facts()
    template = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
    home = re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], template)
    demos = {name: path.read_text(encoding="utf-8") for name, path in DEMOS.items()}
    demos["faiss.html"] = replace_once(
        render_html(load_report()),
        '<section class="panel overview"',
        STUDY_NOTE.format_map(values) + '<section class="panel overview"',
    )
    for name, data, note in [
        ("rollout.html", "sklearn_history/rollout.json.gz", ROLLOUT_NOTE),
        (
            "quora.html",
            "quora/rollout.json.gz",
            QUORA_NOTE.format(probes=256, other="budget.html", alternative=128),
        ),
        (
            "budget.html",
            "quora/budget.json.gz",
            QUORA_NOTE.format(probes=128, other="quora.html", alternative=256),
        ),
        ranking_report(forums=False, reorder=False),
        ranking_report(forums=True, reorder=False),
        ranking_report(forums=False, reorder=True),
        ranking_report(forums=True, reorder=True),
    ]:
        with gzip.open(ROOT / "examples" / data, "rt") as stream:
            rollout = _render(json.load(stream), "compare.html", "__COMPARISON_JSON__")
        panel = '<section class="panel" aria-label="Rollout'
        demos[name] = replace_once(rollout, panel, note + panel)

    output.mkdir(parents=True, exist_ok=True)
    pages = {"index.html": home} | {name: connect(demos[name], name) for name in demos}
    for name, page in pages.items():
        (output / name).write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for the HTML files")
    build(parser.parse_args().output)
