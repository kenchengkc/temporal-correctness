"""Read the official BEIR archive without extracting paths or redistributing text."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

from examples.minilm import cached_file

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/quora.zip"
DIGEST = "56aacd9dcc4d9c093b63f175afdda0e21cbc8442ecf6c717d09de7b358d77531"
DIMENSION = 384


def dataset(cache: Path) -> Path:
    return cached_file(cache / "quora.zip", URL, DIGEST)


def texts(path: Path, name: str) -> dict[str, str]:
    with ZipFile(path) as archive, archive.open(f"quora/{name}.jsonl") as rows:
        return {row["_id"]: row["text"] for row in map(json.loads, rows)}


def judgments(path: Path, split: str) -> dict[str, list[str]]:
    with ZipFile(path) as archive:
        header, *rows = archive.read(f"quora/qrels/{split}.tsv").decode().splitlines()
    if header != "query-id\tcorpus-id\tscore":
        raise ValueError("expected BEIR relevance judgments")
    labels: dict[str, list[str]] = {}
    for row in rows:
        query, doc, score = row.split("\t")
        if score != "1" or doc in labels.setdefault(query, []):
            raise ValueError("expected distinct binary positives")
        labels[query].append(doc)
    return labels
