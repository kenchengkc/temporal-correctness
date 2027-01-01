"""Input, trace lookup, and output publication for the two retrieval commands."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import ExitStack, closing
from decimal import Decimal, InvalidOperation
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar

from ._cli import _rows, read_documents, read_queries
from .disk import DiskIndex
from .replay import Query, Readiness, Reference, Run
from .retrieval import VectorIndex


def add_inputs(parser: argparse.ArgumentParser) -> None:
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
    parser.add_argument("queries", type=Path, help="historical queries in JSONL or Parquet")
    parser.add_argument("--retriever", help="exact MLflow span name for returned documents")
    parser.add_argument("--candidate-span", help="MLflow span name for the candidate pool")
    parser.add_argument(
        "--readiness", type=Path, help="first searchable tick per published vector (JSONL)"
    )
    parser.add_argument("-k", "--k", type=int, default=5, help="maximum hits per query")


def open_panel(
    resources: ExitStack, args: argparse.Namespace
) -> tuple[VectorIndex | DiskIndex, Iterator[Query], Iterator[Readiness] | None]:
    it = read_queries(args.queries, parquet=args.parquet)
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
        rows = read_documents(args.documents, parquet=args.parquet)
        index = VectorIndex(rows, dimension=len(list(first.vector)))

    readiness = (
        (Readiness(**row) for row in _rows(args.readiness)) if args.readiness else None
    )
    return index, queries, readiness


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


def load_run(
    resources: ExitStack,
    path: Path,
    candidates: Path | None,
    retriever: str | None,
    candidate_span: str | None,
    *,
    allow_empty: bool = False,
) -> tuple[Run, Run | None]:
    def plain(source: Path) -> _Trace:
        db = resources.enter_context(closing(sqlite3.connect("")))
        return _Trace(db, source)

    pool: Run | None = plain(candidates) if candidates is not None else None
    if retriever is None:
        return plain(path), pool
    from .mlflow import open_run

    run = resources.enter_context(
        open_run(
            path, retriever=retriever, candidate_span=candidate_span, allow_empty=allow_empty
        )
    )
    if run.candidates is not None:
        pool = run.candidates
    return run.observed, pool


def threshold(text: str) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("expected a decimal threshold") from exc
    if not value.is_finite() or not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("threshold must be in [0, 1]")
    return value


_Row = TypeVar("_Row")


def save_rows(path: Path, rows: Iterable[_Row]) -> Iterator[_Row]:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream)
            yield row


def stage_outputs(resources: ExitStack, *outputs: Path | None) -> dict[Path, Path]:
    paths = [p for p in outputs if p is not None]
    if len(set(paths)) != len(paths):
        raise ValueError("output paths must differ")
    for path in paths:
        if path.is_symlink() or path.exists() or not path.parent.is_dir():
            raise ValueError(f"expected a new file in an existing directory: {path}")
    staged = {}
    for path in paths:
        tmp = resources.enter_context(
            TemporaryDirectory(dir=path.parent, prefix=".revision-report-")
        )
        staged[path] = Path(tmp) / "report"

    return staged


def publish(staged: dict[Path, Path]) -> None:
    # Each link publishes a closed file without overwriting another writer.
    # Roll back our links if publication of any later output fails.
    def undo(path: Path, source: Path) -> None:
        if path.exists() and not path.is_symlink() and path.samefile(source):
            path.unlink(missing_ok=True)

    with ExitStack() as cleanup:
        for path, source in staged.items():
            os.link(source, path)
            cleanup.callback(undo, path, source)
        cleanup.pop_all()
