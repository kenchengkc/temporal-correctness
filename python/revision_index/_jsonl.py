"""Shared strict input reader for retrieval tools."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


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
