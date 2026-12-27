"""Replay historical retrieval from JSON Lines and optionally check a recorded run."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from .replay import Query, Reference, render_html, replay, summarize
from .retrieval import Document, VectorIndex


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


def _observations(path: Path) -> dict[str, list[Reference]]:
    result: dict[str, list[Reference]] = {}
    for row in _rows(path):
        if row.keys() != {"id", "hits"} or not isinstance(row["hits"], list):
            raise ValueError("run rows require id and hits array")
        key = row["id"]
        if not isinstance(key, str) or not key:
            raise ValueError("expected a nonempty run query id")
        if key in result:
            raise ValueError(f"duplicate run query id {key!r}")
        result[key] = [Reference(**hit) for hit in row["hits"]]
    return result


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
    parser.add_argument("documents", type=Path, help="versioned corpus JSONL")
    parser.add_argument("queries", type=Path, help="historical queries JSONL")
    parser.add_argument(
        "--run", type=Path, help="check an observed run, fail on invalid hits"
    )
    parser.add_argument(
        "--min-recall", type=float, help="minimum micro recall of exact as-of hits for --run"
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
    if args.min_recall is not None:
        if not args.run or not 0 <= args.min_recall <= 1:
            parser.error("--min-recall requires --run and a value in [0, 1]")
    try:
        paths = [p for p in (args.html, args.out) if p]
        if len(set(paths)) != len(paths):
            raise ValueError("output paths must differ")
        for path in paths:
            if path.is_symlink() or path.exists() or not path.parent.is_dir():
                raise ValueError(f"expected a new file in an existing directory: {path}")
        queries = [Query(**row) for row in _rows(args.queries)]
        if not queries:
            raise ValueError("empty query file")
        first = list(queries[0].vector)
        index = VectorIndex(
            (Document(**row) for row in _rows(args.documents)), dimension=len(first)
        )
        report = replay(
            index,
            queries,
            k=args.k,
            title=args.title,
            unix_seconds=args.unix_seconds,
            versions=_object(args.versions.read_text("utf-8")) if args.versions else None,
            observed=_observations(args.run) if args.run else None,
        )
        totals = summarize(report)
        required = totals["as_of_hits"]
        if args.min_recall is not None and not required:
            raise ValueError("recall undefined with no expected hits")
        outputs = []
        if args.html:
            outputs.append((args.html, render_html(report)))
        if args.out:
            raw = json.dumps(report, allow_nan=False, separators=(",", ":"))
            outputs.append((args.out, raw + "\n"))
        _write(outputs)
        print(json.dumps(totals, sort_keys=True))
        if totals.get("observed_invalid"):
            return 1
        if (
            args.min_recall is not None
            and totals["observed_overlap"] / required < args.min_recall
        ):
            return 1
        return 0
    except (OSError, ValueError, TypeError, OverflowError, RecursionError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    raise SystemExit(main())
