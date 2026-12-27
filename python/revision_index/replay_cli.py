"""Replay historical retrieval from JSON Lines or Parquet and optionally check a recorded run."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import ExitStack, closing
from decimal import ROUND_FLOOR, Context, Decimal, InvalidOperation
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

from ._jsonl import _object, _rows
from .buckets import summarize_by_time
from .disk import DiskIndex
from .replay import (
    Query,
    Reference,
    Result,
    _labels,
    iter_replay,
    render_html,
    replay,
    summarize,
    summarize_results,
)
from .retrieval import Document, VectorIndex


class _Trace(Mapping[str, list[Reference]]):
    """Temporary disk-backed lookup. A run need not be in query order."""

    def __init__(self, db: sqlite3.Connection, path: Path):
        self.db = db
        db.execute("PRAGMA cache_size=-2048")
        db.execute("CREATE TABLE run(key TEXT PRIMARY KEY,hits TEXT) WITHOUT ROWID")
        self.size = 0
        for row in _rows(path):
            if row.keys() != {"id", "hits"} or not isinstance(row["hits"], list):
                raise ValueError("run rows require id and hits array")
            key = row["id"]
            if not isinstance(key, str) or not key:
                raise ValueError("expected a nonempty run query id")
            try:
                db.execute(
                    "INSERT INTO run VALUES (?,?)",
                    (key, json.dumps(row["hits"], allow_nan=False, separators=(",", ":"))),
                )
            except sqlite3.IntegrityError as e:
                raise ValueError(f"duplicate run query id {key!r}") from e
            self.size += 1

    def __getitem__(self, key: str) -> list[Reference]:
        row = self.db.execute("SELECT hits FROM run WHERE key=?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        return [Reference(**hit) for hit in json.loads(row[0])]

    def __iter__(self) -> Iterator[str]:
        return (key for (key,) in self.db.execute("SELECT key FROM run"))

    def __len__(self) -> int:
        return self.size


def _save_rows(path: Path, rows: Iterable[Result]) -> Iterator[Result]:
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)
            yield row


def _threshold(text: str) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("expected a decimal recall threshold") from exc
    if not value.is_finite() or not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("recall threshold must be in [0, 1]")
    return value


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


def _write(outputs: list[tuple[Path, str]]) -> None:
    # Open both files exclusively before writing any data. A failed second
    # open must not leave the first file behind or overwrite an old report.
    with ExitStack() as cleanup:
        with ExitStack() as handles:
            streams = []
            for path, text in outputs:
                handle = handles.enter_context(path.open("x", encoding="utf-8"))
                cleanup.callback(path.unlink, missing_ok=True)
                streams.append((handle, text))
            for handle, text in streams:
                handle.write(text)
        cleanup.pop_all()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("documents", type=Path, help="JSONL, Parquet or archive path")
    parser.add_argument(
        "--parquet",
        action="store_true",
        help="read queries and any unarchived documents from Parquet",
    )
    parser.add_argument("--archive", action="store_true", help="read a revision-archive file")
    parser.add_argument(
        "--verify", action="store_true", help="fully verify --archive before querying"
    )
    parser.add_argument(
        "--batch-size", type=int, default=128, help="questions per batch (128)"
    )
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
        type=_threshold,
        help="require this exact-set recall in every occupied bucket",
    )
    parser.add_argument("queries", type=Path, help="historical queries in JSONL or Parquet")
    parser.add_argument(
        "--run", type=Path, help="check an observed run, fail on invalid hits"
    )
    parser.add_argument(
        "--min-recall",
        type=_threshold,
        help="minimum micro recall of exact as-of hits for --run",
    )
    parser.add_argument("-k", "--k", type=int, default=5, help="maximum hits per query")
    parser.add_argument("--title", default="Historical retrieval")
    parser.add_argument(
        "--versions", type=Path, help="JSON mapping revision numbers to labels"
    )
    parser.add_argument("--unix-seconds", action="store_true", help="show UTC date labels")
    parser.add_argument("--html", type=Path, help="write a new offline report")
    parser.add_argument("--out", type=Path, help="write a new JSON report")
    args = parser.parse_args()
    if args.min_recall is not None and not args.run:
        parser.error("--min-recall requires --run")
    if args.verify and not args.archive:
        parser.error("--verify requires --archive")
    outputs_requested = (args.jsonl, args.by_time, args.html or args.out)
    if sum(bool(path) for path in outputs_requested) > 1:
        parser.error("choose --jsonl, --by-time or full report outputs")
    if args.bucket_ticks is not None and (not args.by_time or args.bucket_ticks < 1):
        parser.error("--bucket-ticks requires --by-time and a positive width")
    if args.min_bucket_recall is not None and (not args.by_time or not args.run):
        parser.error("--min-bucket-recall requires --by-time and --run")
    if args.k < 1 or args.batch_size < 1:
        parser.error("k and batch size must be positive")
    try:
        stream_path = args.jsonl or args.by_time
        failed_bucket = False
        paths = [p for p in (args.html, args.out, stream_path) if p]
        if len(set(paths)) != len(paths):
            raise ValueError("output paths must differ")
        for path in paths:
            if path.is_symlink() or path.exists() or not path.parent.is_dir():
                raise ValueError(f"expected a new file in an existing directory: {path}")
        with ExitStack() as resources:
            it: Iterator[Query]
            if args.parquet:
                from .parquet import queries as parquet_queries

                it = parquet_queries(args.queries)
            else:
                it = (Query(**row) for row in _rows(args.queries))
            first = next(it, None)
            if first is None:
                raise ValueError("empty query file")
            queries = chain([first], it)
            index: DiskIndex | VectorIndex
            if args.archive:
                index = resources.enter_context(DiskIndex(args.documents))
                if args.verify:
                    index.verify()
            else:
                rows: Iterator[Document]
                if args.parquet:
                    from .parquet import documents

                    rows = documents(args.documents)
                else:
                    rows = (Document(**row) for row in _rows(args.documents))
                index = VectorIndex(rows, dimension=len(list(first.vector)))
            trace = None
            if args.run:
                db = resources.enter_context(closing(sqlite3.connect("")))
                trace = _Trace(db, args.run)
            labels = _object(args.versions.read_text("utf-8")) if args.versions else None
            _labels(args.title, labels)
            outputs = []
            if args.html or args.out:
                report = replay(
                    index,
                    queries,
                    k=args.k,
                    title=args.title,
                    observed=trace,
                    versions=labels,
                    unix_seconds=args.unix_seconds,
                    batch_size=args.batch_size,
                )
                totals = summarize(report)
                if args.html:
                    outputs.append((args.html, render_html(report)))
                if args.out:
                    raw = json.dumps(report, allow_nan=False, separators=(",", ":"))
                    outputs.append((args.out, raw + "\n"))
            else:
                results = iter_replay(
                    index, queries, k=args.k, observed=trace, batch_size=args.batch_size
                )
                if stream_path:
                    tmp = resources.enter_context(
                        TemporaryDirectory(dir=stream_path.parent, prefix=".revision-report-")
                    )
                    stage = Path(tmp) / "rows"
                if args.by_time:
                    totals, failed_bucket = _save_buckets(
                        stage, results, args.bucket_ticks or 1, args.min_bucket_recall
                    )
                else:
                    if args.jsonl:
                        results = _save_rows(stage, results)
                    totals = summarize_results(results)
            required = totals["as_of_hits"]
            if args.min_recall is not None and not required:
                raise ValueError("recall undefined with no expected hits")
            if stream_path:
                os.link(stage, stream_path)
            else:
                _write(outputs)
        print(json.dumps(totals, sort_keys=True))
        if failed_bucket or totals.get("observed_invalid"):
            return 1
        if args.min_recall is not None and _below(
            totals["observed_overlap"], required, args.min_recall
        ):
            return 1
        return 0
    except (
        ImportError,
        OSError,
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
        sqlite3.Error,
    ) as e:
        parser.error(str(e))


if __name__ == "__main__":
    raise SystemExit(main())
