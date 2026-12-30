"""What happens if we reuse one Faiss result for every occurrence of a prompt?"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from revision_index.replay import Evidence, Reference, Result, render_html

from .report import load_report


def verify(
    queries: list[Result],
    spans: Iterable[tuple[str, int, tuple[Reference, ...]]],
) -> None:
    """Require an exact round trip, including rank order, in any trace order."""
    remaining = {q["id"]: q for q in queries}
    for key, cutoff, hits in spans:
        q = remaining.pop(key, None)
        if q is None:
            raise ValueError(f"unexpected or duplicate query ID {key!r}")
        if int(q["cutoff"]) != cutoff:
            raise ValueError(f"cutoff mismatch for {key!r}")
        expected = tuple(Reference(h["id"], int(h["revision"])) for h in q["observed"])
        if hits != expected:
            raise ValueError(f"recorded hits differ for {key!r}")
    if remaining:
        raise ValueError(f"missing query ID {next(iter(remaining))!r}")


def _hits(q: Result, hits: list[Evidence]) -> Iterator[tuple[str, str, int, int]]:
    if len(hits) != 5 or len({h["id"] for h in hits}) != 5:
        raise ValueError(f"expected five distinct documents for {q['id']!r}")
    for h in hits:
        at = h["available_at"]
        if at is None or int(at) > int(q["cutoff"]) or h["status"] != "visible":
            raise ValueError(f"invalid historical hit for {q['id']!r}")
        yield q["id"], h["id"], int(h["revision"]), int(at)


def study(queries: list[Result]) -> pl.DataFrame:
    """Compare query-ID alignment to two deliberately time-blind cache policies."""
    panel = [(q["id"], int(q["cutoff"]), q["text"]) for q in queries]
    prompts = pl.DataFrame(panel, schema=["query", "cutoff", "text"], orient="row")
    if prompts.is_empty() or prompts["query"].n_unique() != len(queries):
        raise ValueError("empty panel or duplicate query ID")
    if any(not key or not text for key, _, text in panel):
        raise ValueError("missing query ID or prompt")
    if prompts.n_unique(["text", "cutoff"]) != len(queries):
        raise ValueError("duplicate prompt at the same cutoff")
    exact = pl.DataFrame(
        [hit[:3] for q in queries for hit in _hits(q, q["as_of"])],
        schema=["query", "doc", "expected"],
        orient="row",
    )
    served = pl.DataFrame(
        [hit for q in queries for hit in _hits(q, q["observed"])],
        schema=["source", "doc", "revision", "published"],
        orient="row",
    )
    # Choose the source question before joining its whole ranked list.
    query = pl.col("query")
    return (
        prompts.sort("cutoff")
        .select(
            query,
            "cutoff",
            query.alias("By query ID"),
            query.first().over("text").alias("Earliest by text"),
            query.last().over("text").alias("Latest by text"),
        )
        .unpivot(index=["query", "cutoff"], variable_name="policy", value_name="source")
        .join(served, on="source")
        .join(exact, on=["query", "doc"], how="left", validate="m:1")
        .group_by("policy")
        .agg(
            pl.len().alias("slots"),
            pl.col("expected").count().alias("id_hits"),
            (pl.col("revision") == pl.col("expected")).sum().alias("exact_hits"),
            (pl.col("published") > pl.col("cutoff")).sum().alias("future_hits"),
        )
        .sort("policy")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--queries", type=Path, help="write query IDs and cutoffs as JSONL")
    output.add_argument(
        "--html", type=Path, help="link the verified trace IDs to the saved report"
    )
    parser.add_argument(
        "--mlflow", type=Path, help="verify an archived copy of the Faiss run"
    )
    parser.add_argument("--retriever", help="MLflow retriever span name")
    args = parser.parse_args()
    if bool(args.mlflow) != bool(args.retriever):
        parser.error("use --mlflow and --retriever together")
    if args.html and not args.mlflow:
        parser.error("--html requires --mlflow")
    report = load_report()
    rows = report["queries"]
    try:
        metrics = study(rows)
        if args.mlflow:
            from revision_index.mlflow import open_run

            with open_run(args.mlflow, retriever=args.retriever) as run:
                verify(rows, ((q, s.cutoff, s.hits) for q, s in run.observed.items()))
                if args.html:
                    report["title"] = "Archived Faiss replay · simulated span times"
                    for row in rows:
                        row["span"] = run.observed[row["id"]].info()
        destination = args.queries or args.html
        if destination:
            with TemporaryDirectory(dir=destination.parent) as tmp:
                path = Path(tmp) / "export"
                if args.html:
                    path.write_text(render_html(report), encoding="utf-8")
                else:
                    with path.open("x", encoding="utf-8") as f:
                        for row in rows:
                            query = {"id": row["id"], "cutoff": int(row["cutoff"])}
                            print(json.dumps(query), file=f)
                os.link(path, destination)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    print("| Alignment | Returned | ID only | ID and revision | Future |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for result in metrics.iter_rows():
        print("| " + " | ".join(map(str, result)) + " |")
