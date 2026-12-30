"""Compare two recorded retrieval runs against a single historical reference."""

from __future__ import annotations

import argparse
import heapq
import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, closing
from decimal import ROUND_CEILING, Context, Decimal
from itertools import chain
from pathlib import Path

from ._cli import INPUT_ERRORS
from ._replay_io import (
    add_inputs,
    load_run,
    open_panel,
    publish,
    save_rows,
    stage_outputs,
    threshold,
)
from .compare import (
    Change,
    Comparison,
    Overlap,
    _add,
    _counts,
    iter_compare,
    summarize_changes,
)
from .replay import _render


def _exceeds_drop(counts: Overlap, maximum: Decimal, name: str) -> bool:
    if not counts["targets"]:
        raise ValueError(f"recall undefined for {name} with no expected hits")
    # Round up at the precision of the threshold. Equality must pass even
    # for thresholds with more significant digits than the default context.
    context = Context(prec=len(maximum.as_tuple().digits), rounding=ROUND_CEILING)
    return context.divide(counts["before"] - counts["after"], counts["targets"]) > maximum


def _failures(total: Comparison, args: argparse.Namespace) -> list[str]:
    failures = []
    if total["challenger_invalid"]:
        failures.append("challenger_invalid")
    if args.max_recall_drop is not None and _exceeds_drop(
        total["published"], args.max_recall_drop, "published"
    ):
        failures.append("max_recall_drop")
    if args.max_searchable_drop is not None and _exceeds_drop(
        total["searchable"], args.max_searchable_drop, "searchable"
    ):
        failures.append("max_searchable_drop")
    if (
        args.max_regressions is not None
        and total["published"]["regressed_queries"] > args.max_regressions
    ):
        failures.append("max_regressions")
    if (
        args.max_searchable_regressions is not None
        and total["searchable"]["regressed_queries"] > args.max_searchable_regressions
    ):
        failures.append("max_searchable_regressions")
    if args.max_target_losses is not None or args.max_target_demotions is not None:
        if not total["eligible_queries"]:
            raise ValueError(
                "target gates require a visible relevant document on at least one query"
            )
        if (
            args.max_target_losses is not None
            and total["target_losses"] > args.max_target_losses
        ):
            failures.append("max_target_losses")
        if (
            args.max_target_demotions is not None
            and total["target_demotions"] > args.max_target_demotions
        ):
            failures.append("max_target_demotions")
    return failures


def _snapshots(db: sqlite3.Connection, rows: Iterable[Change]) -> Iterator[Change]:
    """Bound resident state even if every query carries a distinct snapshot."""
    db.execute("PRAGMA cache_size=-2048")
    db.execute(
        "CREATE TABLE slices (label TEXT PRIMARY KEY, data TEXT NOT NULL) WITHOUT ROWID"
    )
    pending: dict[str, Comparison] = {}

    def flush() -> None:
        db.executemany(
            "INSERT OR REPLACE INTO slices VALUES (?,?)",
            ((label, json.dumps(total)) for label, total in pending.items()),
        )
        pending.clear()

    for row in rows:
        label = row["snapshot"]
        if label not in pending:
            if len(pending) == 256:
                flush()
            saved = db.execute("SELECT data FROM slices WHERE label=?", (label,)).fetchone()
            pending[label] = json.loads(saved[0]) if saved else _counts(row)
        _add(pending[label], row)
        yield row
    flush()


def _save_snapshots(
    db: sqlite3.Connection, path: Path, maximum: Decimal | None
) -> tuple[int, list[str]]:
    count = 0
    examples: list[str] = []
    with path.open("x", encoding="utf-8") as stream:
        for label, raw in db.execute("SELECT label, data FROM slices ORDER BY label"):
            total: Comparison = json.loads(raw)
            failed = maximum is not None and _exceeds_drop(
                total["published"], maximum, f"snapshot {label!r}"
            )
            if failed:
                count += 1
                if len(examples) < 5:
                    examples.append(label)
            print(
                json.dumps(
                    dict(snapshot=label, failed=failed, **total), separators=(",", ":")
                ),
                file=stream,
            )
    return count, examples


def _priority(row: Change) -> int:
    if any(h["status"] != "visible" for h in row["challenger"]["observed"]):
        return 0
    a, b = row["baseline"]["target_rank"], row["challenger"]["target_rank"]
    if a is not None and b is None:
        return 1
    axes = [row["published"]]
    if "searchable" in row:
        axes.append(row["searchable"])
    if any(d["after"] < d["before"] for d in axes):
        return 2
    if a is not None and b is not None and b > a:
        return 3
    if any(d["lost"] for d in axes):
        return 4
    return 5


def _review(rows: Iterator[Change], limit: int | None) -> tuple[Comparison, list[Change]]:
    first = next(rows)  # iter_compare rejects empty rosters.
    total = _counts(first)

    def counted() -> Iterator[Change]:
        for row in chain([first], rows):
            _add(total, row)
            yield row

    # Both paths are stable. A cap affects only the explorer, never the gates.
    if limit is None:
        return total, sorted(counted(), key=_priority)
    return total, heapq.nsmallest(limit, counted(), key=_priority)


def _run(args: argparse.Namespace) -> int:
    with ExitStack() as resources:
        staged = stage_outputs(resources, args.jsonl, args.by_snapshot, args.html)
        index, queries, readiness = open_panel(resources, args)
        baseline, left_pool = load_run(
            resources,
            args.baseline,
            args.baseline_candidates,
            args.retriever,
            args.candidate_span,
        )
        challenger, right_pool = load_run(
            resources,
            args.challenger,
            args.challenger_candidates,
            args.retriever,
            args.candidate_span,
        )
        changes = iter_compare(
            index,
            queries,
            baseline=baseline,
            challenger=challenger,
            k=args.k,
            batch_size=args.batch_size,
            readiness=readiness,
            baseline_candidates=left_pool,
            challenger_candidates=right_pool,
        )
        if args.jsonl:
            changes = save_rows(staged[args.jsonl], changes)
        if args.by_snapshot:
            db = resources.enter_context(closing(sqlite3.connect("")))
            changes = _snapshots(db, changes)
        if args.html:
            total, detail = _review(changes, args.html_limit)
        else:
            total = summarize_changes(changes)
        failures = _failures(total, args)
        count = 0
        examples: list[str] = []
        if args.by_snapshot:
            count, examples = _save_snapshots(
                db, staged[args.by_snapshot], args.max_snapshot_drop
            )
            if count:
                failures.append("max_snapshot_drop")
        if args.html:
            report = dict(
                title=args.title,
                k=args.k,
                summary=total,
                failures=failures,
                queries=detail,
                limits={
                    name: str(value)
                    for name, value in vars(args).items()
                    if name.startswith("max_") and value is not None
                },
                failed_snapshots={"count": count, "examples": examples},
            )
            html = _render(report, "compare.html", "__COMPARISON_JSON__")
            staged[args.html].write_text(html, encoding="utf-8")
        publish(staged)
    print(json.dumps(dict(**total, failures=failures), sort_keys=True))
    return int(bool(failures))


def _limit(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative count")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_inputs(parser)
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="current run JSONL, or MLflow traces with --retriever",
    )
    parser.add_argument(
        "--challenger", type=Path, required=True, help="proposed run in the same format"
    )
    parser.add_argument(
        "--baseline-candidates", type=Path, help="baseline candidate pool JSONL"
    )
    parser.add_argument(
        "--challenger-candidates", type=Path, help="challenger candidate pool JSONL"
    )
    parser.add_argument("--jsonl", type=Path, help="write all paired changes, one per query")
    parser.add_argument(
        "--by-snapshot",
        type=Path,
        help="write JSONL counts per snapshot label (defaults to cutoff)",
    )
    parser.add_argument(
        "--html", type=Path, help="collect all queries into an interactive offline comparison"
    )
    parser.add_argument("--title", default="Retrieval comparison")
    parser.add_argument(
        "--html-limit",
        type=int,
        help="keep only N examples in the explorer, prioritizing invalid hits and losses",
    )
    gates = parser.add_argument_group(
        "rollout gates", "Drops are absolute recall differences in [0, 1]. Equality passes."
    )
    gates.add_argument(
        "--max-recall-drop", type=threshold, help="maximum published recall drop"
    )
    gates.add_argument(
        "--max-searchable-drop", type=threshold, help="maximum searchable recall drop"
    )
    gates.add_argument(
        "--max-snapshot-drop",
        type=threshold,
        help="maximum published recall drop in each snapshot",
    )
    gates.add_argument(
        "--max-regressions", type=_limit, help="maximum queries with lower published overlap"
    )
    gates.add_argument(
        "--max-searchable-regressions",
        type=_limit,
        help="maximum queries with lower searchable overlap",
    )
    gates.add_argument(
        "--max-target-losses",
        type=_limit,
        help="maximum queries losing every visible relevant hit",
    )
    gates.add_argument(
        "--max-target-demotions",
        type=_limit,
        help="maximum queries where the first relevant hit moves down",
    )
    args = parser.parse_args()
    if args.verify and not args.archive:
        parser.error("--verify requires --archive")
    if args.html_limit is not None and (not args.html or args.html_limit < 1):
        parser.error("--html-limit requires --html and a positive count")
    if args.max_searchable_drop is not None and not args.readiness:
        parser.error("--max-searchable-drop requires --readiness")
    if args.max_searchable_regressions is not None and not args.readiness:
        parser.error("--max-searchable-regressions requires --readiness")
    if args.max_snapshot_drop is not None and not args.by_snapshot:
        parser.error("--max-snapshot-drop requires --by-snapshot")
    if args.candidate_span is not None:
        if not args.retriever:
            parser.error("--candidate-span requires --retriever")
        if args.baseline_candidates or args.challenger_candidates:
            parser.error("choose either a candidate span or separate candidate files")
    try:
        return _run(args)
    except INPUT_ERRORS as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
