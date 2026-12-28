"""Replay VersionQA-Legal snapshots with a simulated one-day indexing delay.

Dates label corpus versions. They do not establish publication times or legal validity.
Source: https://huggingface.co/datasets/VersionRAG/VersionQA-Legal
Stuhlmann et al., VersionRAG, https://arxiv.org/abs/2510.08109
Questions and chunking are CC BY 4.0. Contains public sector information licensed
under the Open Government Licence v3.0 (https://www.legislation.gov.uk/).
"""

from __future__ import annotations

import argparse
import csv
import re
from array import array
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path

from examples.minilm import DocumentText, cached_file, encode, write_jsonl

BASE = "https://huggingface.co/datasets/VersionRAG/VersionQA-Legal/resolve"
REVISION = "6490cd770a69ddb451fed57a7cddf8ada9824f16"
CHUNKS = "b058fa60dfac991c7c7ee9056f841f6f85ee6d1e4e8717856cef7e4544fc2a92"
QUESTIONS = "b485657f396b5082eaf892018daa3b55011a120ca18a70c591c420453d7fea15"


def _fetch(cache: Path, name: str, digest: str) -> Path:
    path = cache / "versionqa" / Path(name).name
    return cached_file(path, f"{BASE}/{REVISION}/{name}", digest)


def _documents(path: Path) -> list[DocumentText]:
    """Each version replaces *all* slots in that document, including unchanged text."""
    import pyarrow.parquet as pq

    columns = ["version_raw", "document", "chunk_index", "text"]
    snapshots: dict[tuple[str, str], dict[int, str]] = {}
    for row in pq.read_table(path, columns=columns).to_pylist():
        key = row["version_raw"], row["document"]
        slots = snapshots.setdefault(key, {})
        if row["chunk_index"] in slots:
            raise ValueError(f"duplicate chunk in {key}")
        slots[row["chunk_index"]] = row["text"]

    docs = []
    sizes: dict[str, int] = {}
    for (version, name), slots in sorted(snapshots.items()):
        if sorted(slots) != list(range(len(slots))):
            raise ValueError(f"incomplete snapshot for {name} on {version}")
        day = date.fromisoformat(version).toordinal()
        revision = int(version.replace("-", ""))
        # A shorter document deletes the previous tail, even if a later version grows.
        for i in range(max(len(slots), sizes.get(name, 0))):
            docs.append(DocumentText(f"{name}#{i}", revision, day, slots.get(i)))
        sizes[name] = len(slots)
    return docs


def _questions(path: Path) -> list[tuple[str, str, date]]:
    """Use the explicit date in each version-specific question. Ignore the answers."""
    queries = []
    with path.open(encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), 1):
            if row["type"] != "Version-Specific Content Retrieval":
                continue
            text = row["question"]
            (stamp,) = re.findall(r"\b(?:\d{4}-\d\d-\d\d|\d{1,2} [A-Z][a-z]+ \d{4})\b", text)
            fmt = "%Y-%m-%d" if "-" in stamp else "%d %B %Y"
            queries.append((f"versionqa-{i}", text, datetime.strptime(stamp, fmt).date()))
    return queries


def _schedule(docs: list[DocumentText], *, reuse: bool) -> Iterator[dict[str, object]]:
    # Reuse an embedding only if that exact text finished indexing on an earlier
    # snapshot. A repeated chunk on the same day must still wait for its first job.
    first_ready: dict[str, int] = {}
    for d in docs:
        if d.text is None:
            continue
        tick = d.available_at + 1
        if reuse:
            tick = max(d.available_at, first_ready.setdefault(d.text, tick))
        yield dict(id=d.id, revision=d.revision, ready_at=tick)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the JSONL files")
    parser.add_argument("--cache", type=Path, default=Path(".replay-cache"))
    args = parser.parse_args()
    output: Path = args.output
    if output.exists():
        parser.error(f"choose a new directory, {output} exists")
    docs = _documents(_fetch(args.cache, "chunks/chunks.parquet", CHUNKS))
    queries = _questions(_fetch(args.cache, "evaluation/evaluation_set.csv", QUESTIONS))
    # Batch similarly sized inputs to reduce padding. Keep one compact
    # float32 copy per distinct text, independent of document identity.
    texts = sorted(
        {d.text for d in docs if d.text is not None} | {q[1] for q in queries},
        key=lambda text: (len(text), text),
    )
    print(f"Encoding {len(texts)} distinct texts with MiniLM", flush=True)
    vectors = {
        text: array("f", vector)
        for text, vector in zip(texts, encode(texts, args.cache), strict=True)
    }
    output.mkdir(parents=True)
    write_jsonl(
        output / "documents.jsonl",
        (
            dict(
                id=d.id,
                revision=d.revision,
                available_at=d.available_at,
                vector=None if d.text is None else vectors[d.text].tolist(),
            )
            for d in docs
        ),
    )
    write_jsonl(output / "ready.jsonl", _schedule(docs, reuse=False))
    write_jsonl(output / "cached.jsonl", _schedule(docs, reuse=True))
    write_jsonl(
        output / "queries.jsonl",
        (
            dict(
                id=key,
                text=text,
                cutoff=day.toordinal(),
                snapshot=day.isoformat(),
                vector=vectors[text].tolist(),
            )
            for key, text, day in queries
        ),
    )
    print(f"{len(docs)} rows and {len(queries)} queries in {output}")


if __name__ == "__main__":
    main()
