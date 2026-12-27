# Revision Index

[![Verify](https://github.com/kenchengkc/temporal-correctness/actions/workflows/verify.yml/badge.svg)](https://github.com/kenchengkc/temporal-correctness/actions/workflows/verify.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-006456)](LICENSE)

**Could your retriever have returned that document when the question was asked?**

Revision Index reconstructs a changing corpus at each query timestamp and
checks a recorded retrieval run against an exact top-k search. It catches
future revisions, superseded results and missing evidence. The Rust engine
runs locally through Python or the CLI. It also supports
[point-in-time joins for ML features](docs/joins.md).

## Try it

From a checkout with Python 3.11+ and Rust 1.89+, run the bundled
[three-query example](examples/retrieval) in a fresh virtual environment.
No model downloads, API keys or services are needed.

```sh
python -m pip install .
d=examples/retrieval
revision-replay "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --run "$d/run.jsonl" --min-recall 1 --html demo.html
```

Open `demo.html`. For the first question, both results from the latest
corpus arrived too late. Dropping those hits leaves an empty list.
Searching the historical corpus recovers the guide and the note.
The supplied trace matches all six expected hits.

[Audit your own run](docs/retrieval.md) · [Replay a large corpus](docs/archive.md) · [Contribute](CONTRIBUTING.md)

## Use it in Python

```python
from revision_index.retrieval import Document, VectorIndex

index = VectorIndex(
    [
        Document("guide", revision=1, available_at=10, vector=[0.8, 0.6]),
        Document("guide", revision=2, available_at=20, vector=[0.0, 1.0]),
        Document("note", revision=1, available_at=12, vector=[0.6, 0.8]),
        Document("note", revision=2, available_at=30, vector=None),
    ],
    dimension=2,
)

hits = index.search_many([[1, 0]] * 3, cutoffs=[15, 20, 30], k=1)
assert [(h.id, h.revision) for [h] in hits] == [("guide", 1), ("note", 1), ("guide", 2)]
```

The highest released revision wins. A null vector deletes an ID.
Missing availability excludes a revision. Search orders visible rows
by inner product, breaking ties by document ID. Normalize both sides
for cosine similarity.

## Why version IDs matter

Across 30 questions and seven scikit-learn releases, matching only the
document ID gave credit for **296 wrong revisions**. In a second experiment,
we delayed one batch of embeddings. Every retrieved version was valid and
overall recall reached 96.7%, yet recall on the affected release fell to
76.7%. A [per-release recall gate](examples/sklearn_history/FAISS.md#a-delayed-embedding-batch)
caught the failure.

[![Compare document revisions across releases in the offline report](https://raw.githubusercontent.com/kenchengkc/temporal-correctness/fc2773da53807576685d823663dff9adf132b0e6/docs/retrieval.png)](https://github.com/kenchengkc/temporal-correctness/raw/fc2773da53807576685d823663dff9adf132b0e6/docs/retrieval.html)

[Download the interactive report](https://github.com/kenchengkc/temporal-correctness/raw/fc2773da53807576685d823663dff9adf132b0e6/docs/retrieval.html) · [Reproduce the MiniLM study](examples/sklearn_history/README.md)

## Choose a workflow

| Goal | Guide |
| --- | --- |
| Search in memory | [Visibility windows and the interval tree](docs/retrieval-design.md) |
| Evaluate a corpus larger than RAM | [Disk archives and streaming replay](docs/archive.md) |
| Read embeddings from Polars or Arrow | [Parquet input](docs/parquet.md) |
| Audit feature lineage | [Feature tables and time cutoffs](docs/audit.md) |
| Check performance and correctness | [Benchmarks](benchmarks/README.md) · [Verification](docs/verification.md) |

In one [offline benchmark](benchmarks/disk.md), 11.08 GiB of embeddings
exceeded the host's 9.73 GiB of RAM. The search process peaked at
43.2 MiB RSS and took a median of 40 seconds per batch of 64 queries.
OS file caching and disk storage are separate from process RSS.

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, focused tests and the
source layout. The [MIT license](LICENSE) covers the project. External
models and source archives retain their own licenses.
