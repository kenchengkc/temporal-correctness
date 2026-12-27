"""Build and inspect a read-only archive for exact historical retrieval."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

from ._jsonl import _rows
from .disk import DiskIndex
from .retrieval import Document


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="stream versioned documents into a new archive")
    build.add_argument("documents", type=Path, help="documents in JSONL or Parquet")
    build.add_argument("--parquet", action="store_true", help="read documents from Parquet")
    build.add_argument("archive", type=Path, help="new file in an existing directory")
    build.add_argument("--dimension", type=int, required=True, help="embedding width")
    commands.add_parser("info", help="read the manifest").add_argument("archive", type=Path)
    verify = commands.add_parser(
        "verify", help="read and check all source rows and derived windows"
    )
    verify.add_argument("archive", type=Path)
    verify.add_argument("--expect", help="require this independently recorded fingerprint")
    args = parser.parse_args()
    try:
        if args.command == "build":
            rows: Iterator[Document]
            if args.parquet:
                from .parquet import documents

                rows = documents(args.documents)
            else:
                rows = (Document(**row) for row in _rows(args.documents))
            reader = DiskIndex.build(args.archive, rows, dimension=args.dimension)
        else:
            reader = DiskIndex(args.archive)
        with reader:
            if args.command == "verify":
                reader.verify()
                if args.expect is not None and reader.fingerprint != args.expect:
                    raise ValueError("archive does not match the expected fingerprint")
            print(
                json.dumps(dict(reader.stats, fingerprint=reader.fingerprint), sort_keys=True)
            )
        return 0
    except (
        ImportError,
        OSError,
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
        sqlite3.Error,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
