# Revision Index

[![Verify](https://github.com/kenchengkc/temporal-correctness/actions/workflows/verify.yml/badge.svg)](https://github.com/kenchengkc/temporal-correctness/actions/workflows/verify.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-006456)](LICENSE)

**Which documents should your retriever have found when the question was asked?**

Revision Index compares recorded search results with the exact top-k
documents available at query time. The [Rust index](src/retrieval.rs)
tracks which revisions were visible. The [Python audit](python/revision_index/replay.py)
identifies where hits went missing and ranks delayed embeddings by how many
hits they could recover.

[Download the offline demo](https://github.com/kenchengkc/temporal-correctness/raw/720d9972e785b4a6477ccd729ff4343fda74a9ad/report.html) · [Audit a run](docs/retrieval.md) · [Contribute](CONTRIBUTING.md)

## A delayed batch in Faiss

We replayed 30 questions across seven scikit-learn releases with MiniLM
and Faiss. We held back 52 embeddings in the last release. Every returned
revision was valid. Recall@5 was **96.7% overall and 76.7% on that release**.

[![The release chart and the effect of restoring 15 embeddings](https://raw.githubusercontent.com/kenchengkc/temporal-correctness/720d9972e785b4a6477ccd729ff4343fda74a9ad/preview.png)](https://github.com/kenchengkc/temporal-correctness/raw/720d9972e785b4a6477ccd729ff4343fda74a9ad/report.html)

Open the demo, select **1.7.2** and move the slider to **15**. Restoring
those embeddings recovered 143 of 150 exact hits, up from 115. We rebuilt
the index after each repair. With each question held out in turn, the
same budget recovered 134 hits. [Reproduce the experiment](examples/sklearn_history/FAISS.md).

Recall here measures agreement with exact search on the same embeddings.
It does not measure answer quality.

In a [second study on VersionQA](examples/versionqa.md), a simulated
one-day delay left 96 questions with five valid results each. For 25 of
those questions, **all five exact hits were missing**.

## Try three failures

From a checkout with Python 3.11+ and Rust 1.89+, install in a virtual
environment. The example needs no model or API key.

```sh
python -m pip install .
d=examples/retrieval
revision-replay "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --readiness "$d/ready.jsonl" --candidates "$d/candidates.jsonl" \
  --run "$d/served.jsonl" --html diagnosis.html
```

Open `diagnosis.html`. The retriever found three of six exact hits. Search
missed one ready vector, and final selection dropped another. The embedding
for revision 2 of `guide` arrived one tick after the last query.

Replace `--html diagnosis.html` with `--backfill plan.jsonl` to see which
miss a backfill could fix. Only `guide` appears in the plan.
[How the diagnosis works](docs/diagnosis.md).

## Search in Python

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
Missing availability excludes a revision. Search orders visible documents
by inner product, breaking ties by ID. Normalize both sides for cosine similarity.

## Guides

| Task | Start here |
| --- | --- |
| Understand historical top-k search | [Visibility windows and the interval tree](docs/retrieval-design.md) |
| Evaluate a corpus larger than RAM | [Disk archives and streaming replay](docs/archive.md) |
| Read embeddings from Polars or Arrow | [Parquet inputs](docs/parquet.md) |
| Build ML features without future data | [Point-in-time joins](docs/joins.md) · [Lineage audit](docs/audit.md) |
| Inspect the evidence | [Benchmarks](benchmarks/README.md) · [Correctness checks](docs/verification.md) |

The [MIT license](LICENSE) covers the code. External data and models
retain their own licenses.
