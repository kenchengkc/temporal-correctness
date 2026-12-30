# Revision Index

[![Verify](https://github.com/kenchengkc/temporal-correctness/actions/workflows/verify.yml/badge.svg)](https://github.com/kenchengkc/temporal-correctness/actions/workflows/verify.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-006456)](LICENSE)

**Which documents should your retriever have found when the question was asked?**

Revision Index replays a recorded search against two exact rankings.
**Published** ranks the document versions current at query time.
**Searchable** ranks only those whose embeddings were ready. The [Rust index](src/retrieval.rs)
computes both in one pass. Use the [Python audit](python/revision_index/replay.py)
or CLI to trace missing hits to indexing, candidate search or final selection.

[Download the offline demo](https://github.com/kenchengkc/temporal-correctness/raw/05aa1ad2257be1af3a9e7c7910133b3330ad4602/report.html) · [Audit a run](docs/retrieval.md) · [Contribute](CONTRIBUTING.md)

## A delayed batch in Faiss

We replayed 30 questions across seven scikit-learn releases with MiniLM
and Faiss. We held back 52 embeddings in the last release. Faiss found
**150/150 searchable hits** on that release, but only **115/150 published
hits**. Delayed embeddings accounted for all 35 misses.

[![The release chart and the effect of restoring 15 embeddings](https://raw.githubusercontent.com/kenchengkc/temporal-correctness/05aa1ad2257be1af3a9e7c7910133b3330ad4602/preview.png)](https://github.com/kenchengkc/temporal-correctness/raw/05aa1ad2257be1af3a9e7c7910133b3330ad4602/report.html)

Open the demo, select **1.7.2** and move the slider to **15**. Restoring
those embeddings recovered 143 of 150 exact hits, up from 115. We rebuilt
the index after each repair. With each question held out in turn, the
same budget recovered 134 hits. [Reproduce the experiment](examples/sklearn_history/FAISS.md).

Could we choose the repairs before seeing the new questions? In a
[six-release simulation](examples/sklearn_history/TRANSFER.md), prioritizing
APIs from the previous release’s rankings beat random selection by 8.23
percentage points when the same questions recurred. With questions from
the target module held out, the edge fell to 0.75 points. Both estimates
use 15 repairs per release and average over ties.

Search quality can also change while published recall stays flat. On
[VersionQA](examples/versionqa.md), 25 questions had five pending targets
and five searchable alternatives. Raising Faiss HNSW `efSearch` from 5 to 10
improved searchable hits from **90 to 109 out of 125** on those questions.
Published hits stayed at zero. Both measures compare document IDs and
revisions with exact search. Neither measures answer quality.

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

Open `diagnosis.html`. The retriever recovered three of six published hits.
Search missed one ready vector, and final selection dropped another. The
embedding for revision 2 of `guide` arrived one tick after the last query.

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

## When a release date loses the time

Two Super Micro Computer 10-Qs arrived two minutes apart. At 16:48,
rounding both times to midnight chose the December report. Rounding to
day end chose March. **The recorded answer was September.**

[Move the decision clock](https://github.com/kenchengkc/temporal-correctness/raw/refs/heads/main/examples/filing_clocks/replay.html)
in the offline demo, [replay 5,701 filings](examples/filing_clocks)
or [audit your own data](docs/bounds.md).
The Rust algorithm finds how many source revisions can win and whether
a particular claim is certain, ambiguous or impossible.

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
