"""Read the twelve BEIR CQADupStack forums for title-only duplicate retrieval."""

from __future__ import annotations

import json
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

from examples.minilm import cached_file

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/cqadupstack.zip"
DIGEST = "6072f7d345496387d24194c8af35c5fb6c2f0e5f9130c5b4a78b98bbfac88558"
FORUMS = (
    "android",
    "english",
    "gaming",
    "gis",
    "mathematica",
    "physics",
    "programmers",
    "stats",
    "tex",
    "unix",
    "webmasters",
    "wordpress",
)


def dataset(cache: Path) -> Path:
    return cached_file(cache / "cqadupstack.zip", URL, DIGEST)


def ranges(ids: list[str]) -> dict[str, tuple[int, int]]:
    """Contiguous forum slices in the shared corpus matrix."""
    result = {}
    start = 0
    for forum, group in groupby(ids, key=lambda key: key.split(":", 1)[0]):
        if forum in result or forum not in FORUMS:
            raise ValueError("expected a contiguous block per forum")
        stop = start + sum(1 for _ in group)
        result[forum] = (start, stop)
        start = stop
    return result


def _texts(archive: ZipFile, forum: str, file: str) -> dict[str, str]:
    field = "title" if file == "corpus" else "text"
    result: dict[str, str] = {}
    with archive.open(f"cqadupstack/{forum}/{file}.jsonl") as rows:
        for line in rows:
            # Each query repeats the forum's question metadata. In the pinned archive
            # it is the final field, so only decode the ID and the title before it.
            if file == "queries" and (end := line.find(b', "metadata":')) >= 0:
                line = line[:end] + b"}"
            row = json.loads(line.decode("utf-8"))
            if not isinstance(row, dict):
                raise ValueError(f"expected a JSON object in {forum}/{file}.jsonl")
            key, text = row.get("_id"), row.get(field)
            if not isinstance(key, str) or not key.strip() or ":" in key:
                raise ValueError(f"invalid ID in {forum}/{file}.jsonl")
            key = f"{forum}:{key}"
            if key in result:
                raise ValueError(f"duplicate ID {key} in {file}.jsonl")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"missing {field} for {key}")
            result[key] = text
    return result


def _labels(archive: ZipFile, forum: str) -> dict[str, list[str]]:
    rows = archive.read(f"cqadupstack/{forum}/qrels/test.tsv").decode().splitlines()
    if len(rows) < 2 or rows[0] != "query-id\tcorpus-id\tscore":
        raise ValueError(f"expected BEIR test judgments for {forum}")
    labels: dict[str, list[str]] = {}
    for row in rows[1:]:
        query, doc, score = row.split("\t")
        query, doc = f"{forum}:{query}", f"{forum}:{doc}"
        if score != "1" or doc in labels.setdefault(query, []):
            raise ValueError("expected distinct binary positives")
        labels[query].append(doc)
    return labels


def judgments(path: Path) -> dict[str, list[str]]:
    """Audit against the original judgments without decompressing the titles and bodies."""
    with ZipFile(path) as archive:
        return {key: docs for f in FORUMS for key, docs in _labels(archive, f).items()}


def load(path: Path) -> tuple[dict[str, str], dict[str, str], dict[str, list[str]]]:
    """Preserve corpus and test judgment order within each forum."""
    docs: dict[str, str] = {}
    queries: dict[str, str] = {}
    labels: dict[str, list[str]] = {}
    with ZipFile(path) as archive:
        for forum in FORUMS:
            docs.update(_texts(archive, forum, "corpus"))
            questions = _texts(archive, forum, "queries")
            for query, relevant in _labels(archive, forum).items():
                if query not in questions or any(doc not in docs for doc in relevant):
                    raise ValueError(f"unknown query or document in {forum} judgments")
                queries[query] = questions[query]
                labels[query] = relevant
    return docs, queries, labels
