"""Replay historical retrieval from JSON Lines or Parquet and optionally check a recorded run."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter
from collections.abc import Iterable
from contextlib import ExitStack, closing
from decimal import ROUND_FLOOR, Context, Decimal
from pathlib import Path

from ._cli import INPUT_ERRORS, _object
from ._replay_io import (
    add_inputs,
    load_run,
    open_panel,
    publish,
    save_rows,
    stage_outputs,
    threshold,
)
from ._stages import _Plan
from .buckets import summarize_by_time
from .replay import (
    Result,
    _labels,
    iter_replay,
    render_html,
    replay,
    summarize,
    summarize_results,
)


def _save_plan(path: Path, rows: Iterable[Result]) -> dict[str, int]:
    with closing(sqlite3.connect("")) as db:
        plan = _Plan(db)
        totals = summarize_results(plan.track(rows))
        with path.open("x", encoding="utf-8") as f:
            for repair in plan.repairs():
                print(json.dumps(repair, separators=(",", ":")), file=f)
        return totals


def _below(hits: int, expected: int, minimum: Decimal) -> bool:
    # The threshold is exactly representable at its own precision. Rounding
    # a ratio down to that precision cannot move it across the threshold.
    context = Context(prec=len(minimum.as_tuple().digits), rounding=ROUND_FLOOR)
    return context.divide(hits, expected) < minimum


def _save_buckets(
    path: Path, rows: Iterable[Result], width: int, minimum: Decimal | None
) -> tuple[dict[str, int], bool]:
    totals: Counter[str] = Counter()
    failed = False
    with path.open("x", encoding="utf-8") as f:
        for bucket in summarize_by_time(rows, bucket_ticks=width):
            counts = bucket["counts"]
            totals.update(counts)
            if minimum is not None:
                if not counts["as_of_hits"]:
                    raise ValueError(
                        f"recall undefined in bucket starting at {bucket['first']}"
                    )
                if _below(counts["observed_overlap"], counts["as_of_hits"], minimum):
                    failed = True
            print(json.dumps(bucket, sort_keys=True, separators=(",", ":")), file=f)
    return dict(totals), failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument(
        "--jsonl", type=Path, help="stream one result per line instead of a full report"
    )
    parser.add_argument(
        "--by-time", type=Path, help="write chronological JSONL counts by cutoff"
    )
    parser.add_argument(
        "--bucket-ticks", type=int, help="group this many ticks per time bucket (default 1)"
    )
    parser.add_argument(
        "--min-bucket-recall",
        type=threshold,
        help="require this exact-set recall in every occupied bucket",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--run", type=Path, help="check an observed run, fail on invalid hits"
    )
    source.add_argument("--mlflow", type=Path, help="read MLflow Trace.to_json() lines")
    parser.add_argument(
        "--candidates", type=Path, help="candidate pool before final selection (JSONL)"
    )
    parser.add_argument(
        "--backfill", type=Path, help="write a ranked JSONL plan for pending vectors"
    )
    parser.add_argument(
        "--min-recall",
        type=threshold,
        help="minimum micro recall of exact as-of hits",
    )
    parser.add_argument(
        "--min-searchable-recall",
        type=threshold,
        help="minimum micro recall of the exact top k among ready revisions",
    )
    parser.add_argument("--title", default="Historical retrieval")
    parser.add_argument(
        "--versions", type=Path, help="JSON mapping revision numbers to labels"
    )
    parser.add_argument("--unix-seconds", action="store_true", help="show UTC date labels")
    parser.add_argument("--html", type=Path, help="write a new offline report")
    parser.add_argument("--out", type=Path, help="write a new JSON report")
    args = parser.parse_args()
    recorded = args.run or args.mlflow
    if args.mlflow and not args.retriever:
        parser.error("--mlflow requires --retriever")
    if not args.mlflow and (args.retriever is not None or args.candidate_span is not None):
        parser.error("--retriever and --candidate-span require --mlflow")
    if args.candidate_span is not None and args.candidates:
        parser.error("choose --candidates or --candidate-span")
    if args.min_recall is not None and not recorded:
        parser.error("--min-recall requires --run or --mlflow")
    if args.min_searchable_recall is not None and not (recorded and args.readiness):
        parser.error(
            "--min-searchable-recall requires --readiness and either --run or --mlflow"
        )
    if args.candidates and not recorded:
        parser.error("--candidates requires --run or --mlflow")
    if args.backfill and not args.readiness:
        parser.error("--backfill requires --readiness")
    if args.verify and not args.archive:
        parser.error("--verify requires --archive")
    outputs_requested = (args.jsonl, args.by_time, args.backfill, args.html or args.out)
    if sum(bool(path) for path in outputs_requested) > 1:
        parser.error("choose --jsonl, --by-time, --backfill or full report outputs")
    if args.bucket_ticks is not None and (not args.by_time or args.bucket_ticks < 1):
        parser.error("--bucket-ticks requires --by-time and a positive width")
    if args.min_bucket_recall is not None and (not args.by_time or not recorded):
        parser.error("--min-bucket-recall requires --by-time and either --run or --mlflow")
    if args.k < 1 or args.batch_size < 1:
        parser.error("k and batch size must be positive")
    try:
        return _run(args)
    except INPUT_ERRORS as e:
        parser.error(str(e))


def _run(args: argparse.Namespace) -> int:
    stream_path = args.jsonl or args.by_time or args.backfill
    failed_bucket = False
    with ExitStack() as resources:
        staged = stage_outputs(resources, args.html, args.out, stream_path)
        index, queries, readiness = open_panel(resources, args)
        trace = candidates = None
        if args.run or args.mlflow:
            trace, candidates = load_run(
                resources,
                args.run or args.mlflow,
                args.candidates,
                args.retriever,
                args.candidate_span,
            )
        labels = _object(args.versions.read_text("utf-8")) if args.versions else None
        _labels(args.title, labels)

        if args.html or args.out:
            report = replay(
                index,
                queries,
                k=args.k,
                title=args.title,
                observed=trace,
                readiness=readiness,
                candidates=candidates,
                versions=labels,
                unix_seconds=args.unix_seconds,
                batch_size=args.batch_size,
            )
            totals = summarize(report)
            if args.html:
                staged[args.html].write_text(render_html(report), encoding="utf-8")
            if args.out:
                raw = json.dumps(report, allow_nan=False, separators=(",", ":"))
                staged[args.out].write_text(raw + "\n", encoding="utf-8")
        else:
            results = iter_replay(
                index,
                queries,
                k=args.k,
                observed=trace,
                batch_size=args.batch_size,
                readiness=readiness,
                candidates=candidates,
            )
            if args.backfill:
                totals = _save_plan(staged[args.backfill], results)
            elif args.by_time:
                totals, failed_bucket = _save_buckets(
                    staged[args.by_time],
                    results,
                    args.bucket_ticks or 1,
                    args.min_bucket_recall,
                )
            else:
                if args.jsonl:
                    results = save_rows(staged[args.jsonl], results)
                totals = summarize_results(results)
        required = totals["as_of_hits"]
        if args.min_recall is not None and not required:
            raise ValueError("recall undefined with no expected hits")
        if args.min_searchable_recall is not None and not totals["searchable_hits"]:
            raise ValueError("searchable recall undefined with no searchable hits")
        publish(staged)
    print(json.dumps(totals, sort_keys=True))
    if failed_bucket or totals.get("observed_invalid"):
        return 1
    if args.min_recall is not None and _below(
        totals["observed_overlap"], required, args.min_recall
    ):
        return 1
    if args.min_searchable_recall is not None and _below(
        totals["searchable_overlap"],
        totals["searchable_hits"],
        args.min_searchable_recall,
    ):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
