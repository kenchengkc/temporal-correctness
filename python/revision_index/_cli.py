"""Input readers and user-facing errors shared by the archive and replay commands."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .retrieval import Document

if TYPE_CHECKING:
    from .replay import Query

INPUT_ERRORS = (
    ImportError,
    OSError,
    ValueError,
    TypeError,
    OverflowError,
    RecursionError,
    sqlite3.Error,
)


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate JSON key")
    return data


def _object(line: str) -> dict[str, Any]:
    data = json.loads(line, object_pairs_hook=_unique)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    row = _object(line)
                    if (
                        "vector" in row
                        and row["vector"] is not None
                        and not isinstance(row["vector"], list)
                    ):
                        raise ValueError("expected a vector array or null")
                except ValueError as e:
                    raise ValueError(f"{path}:{i}: {e}") from e
                yield row


def read_documents(path: Path, *, parquet: bool) -> Iterator[Document]:
    if parquet:
        from .parquet import documents

        return documents(path)
    return (Document(**row) for row in _rows(path))


def read_queries(path: Path, *, parquet: bool) -> Iterator[Query]:
    from .replay import Query

    if parquet:
        from .parquet import queries

        return queries(path)
    return (Query(**row) for row in _rows(path))
