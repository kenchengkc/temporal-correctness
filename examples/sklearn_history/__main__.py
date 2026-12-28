"""Build versioned embeddings and queries from pinned public artifacts on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from examples.minilm import MODEL, encode, write_jsonl

from .corpus import build, sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for JSONL and labels")
    parser.add_argument("--cache", type=Path, default=Path(".replay-cache"))
    args = parser.parse_args()
    output: Path = args.output
    if output.exists():
        parser.error(f"choose a new directory, {output} exists")
    releases = sources()
    docs = build(args.cache)
    questions = json.loads(Path(__file__).with_name("questions.json").read_text("utf-8"))
    texts = [d.text for d in docs if d.text is not None] + [q["text"] for q in questions]
    print(f"Encoding {len(texts)} summaries and questions with {MODEL}", flush=True)
    vectors = iter(list(encode(texts, args.cache)))
    output.mkdir(parents=True)
    write_jsonl(
        output / "documents.jsonl",
        (
            {
                "id": d.id,
                "revision": d.revision,
                "available_at": d.available_at,
                "vector": None if d.text is None else next(vectors),
            }
            for d in docs
        ),
    )
    queries = [dict(q, vector=v) for q, v in zip(questions, vectors, strict=True)]
    write_jsonl(
        output / "queries.jsonl",
        (
            dict(q, id=f"{q['id']}@{s.version}", snapshot=s.version, cutoff=s.available_at)
            for s in releases
            for q in queries
        ),
    )
    labels = {str(i): src.version for i, src in enumerate(releases, 1)}
    (output / "versions.json").write_text(json.dumps(labels, indent=2) + "\n", "utf-8")
    print(f"{len(docs)} rows and {len(queries) * len(releases)} queries in {output}")


if __name__ == "__main__":
    main()
