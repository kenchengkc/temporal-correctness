# Revision Index

[![Verify](https://github.com/kenchengkc/temporal-correctness/actions/workflows/verify.yml/badge.svg)](https://github.com/kenchengkc/temporal-correctness/actions/workflows/verify.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-006456)](LICENSE)

**Could your retriever have returned that document when the question was asked?**

Revision Index reconstructs a changing knowledge base at each query timestamp,
runs exact vector search, and checks the evidence returned by a RAG pipeline.
It exposes a dependency-free Rust core through Python and a local CLI.
It also supports [point-in-time joins for ML features](docs/joins.md).

[Download the interactive report](https://github.com/kenchengkc/temporal-correctness/raw/refs/heads/main/docs/retrieval.html)
· [Audit your own run](docs/retrieval.md)
· [Replay large corpora](docs/archive.md)
· [Reproduce the study](examples/sklearn_history/README.md)
· [Read the algorithm](docs/retrieval-design.md)

[![Historical retrieval report with a release timeline and side-by-side document revisions](docs/retrieval.png)](https://github.com/kenchengkc/temporal-correctness/raw/refs/heads/main/docs/retrieval.html)

## Why version IDs matter

We embedded 30 developer questions and the API summaries from seven
scikit-learn releases with a fixed MiniLM encoder. For each question and
release, we asked for five results. We compared the final release against
a corpus rebuilt at the historical cutoff.

**Matching document IDs alone gave credit for 296 wrong revisions.**
The two rankings shared 877 of 1,050 IDs, but only 581 exact ID/version
pairs. A retriever can cite the right API and still show an edit that
hadn't been published.

| Retrieval strategy | Historical top-five hits recovered | Queries with a visible target found |
| --- | ---: | ---: |
| Search latest, discard invalid hits | 581 / 1,050 | 101 / 157 |
| Search every latest document, filter, then take five | 641 / 1,050 | 103 / 157 |
| Rank only versions visible at query time | 1,050 / 1,050 | 146 / 157 |

The final row is the exact reference. A separate [Faiss replay](examples/sklearn_history/FAISS.md)
rebuilt the index at each cutoff and agreed on all 1,050 hits. The target
column counts questions with at least one designated API in the historical
corpus. The panel deliberately includes API changes. These numbers measure
document provenance and retrieval on this sample. They do not measure
generated answer quality or pretraining contamination.

A [simulated delayed embedding batch](examples/sklearn_history/FAISS.md#a-delayed-embedding-batch)
shows why aggregate recall can miss a broken release. Every returned
document was valid and overall recall was **96.7%**. Recall for the last
release dropped to **76.7%**. A 95% per-release gate caught the failure.

## Try it locally

Use Python 3.11+ and Rust 1.89+ in a fresh virtual environment. From the
repository root, run the three-query [fixture](examples/retrieval).
It needs no downloaded model, credentials or running service.

```sh
python -m pip install .
d=examples/retrieval
revision-replay "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --run "$d/run.jsonl" --min-recall 1 --html demo.html
```

Open `demo.html` in a browser. In the first question, the latest search
returns two future revisions. Filtering them leaves no results. Historical
search recovers the guide and the note. The supplied trace matches all six
expected hits. Replace it with your own [recorded results](docs/retrieval.md#recorded-results)
to check an existing system in CI.

## Replay a large corpus

We tested two different limits on a shared Linux CPU machine.

| Workload | Checked result | Peak process memory |
| --- | --- | ---: |
| [8,388,608 revisions](benchmarks/disk.md) with 11.08 GiB of embeddings on a 9.73 GiB host | All 630 top-ten hits across 64 queries matched a separate NumPy scan, including original rows and exact scores | 65.2 MiB build, 43.2 MiB search |
| [1,000,000 questions](benchmarks/trace.md) with a reverse-ordered trace over a small corpus | All 1,000,000 output rows and 17 summary counters matched an analytic reference | 24.7 MiB replay |

These measure process RSS. Disk space and OS file caching are separate.
The large archive took 218 s to build and a median of 40 s per repeated
batch of 64 questions. The intended use is offline evaluation.

Build a reusable archive from unsorted revisions and stream one audit
result per line. The archive and query batches can have very different
sizes. This example uses the fixture from above.

```sh
revision-archive build "$d/documents.jsonl" demo.ri --dimension 2
revision-replay demo.ri "$d/queries.jsonl" --archive --verify -k 2 \
  --run "$d/run.jsonl" --batch-size 2 --jsonl results.jsonl
```

The CLI accepts [Parquet embeddings from Polars and Arrow](docs/parquet.md)
and can check a recorded trace in any order. A temporary disk table
tracks query IDs, so an audit can reject a duplicate on the final line
without keeping the whole run in memory. For large runs, request counts
or JSON Lines. Full JSON and HTML reports keep all results in memory.

## Use the index in Python

```python
from revision_index.retrieval import Document, VectorIndex

index = VectorIndex([
    Document("guide", revision=1, available_at=10, vector=[0.8, 0.6]),
    Document("guide", revision=2, available_at=20, vector=[0.0, 1.0]),
    Document("note", revision=1, available_at=12, vector=[0.6, 0.8]),
    Document("note", revision=2, available_at=30, vector=None),
], dimension=2)

queries = [[1, 0], [1, 0], [1, 0]]
hits = index.search_many(queries, cutoffs=[15, 20, 30], k=1)
assert [(h.id, h.revision) for [h] in hits] == [
    ("guide", 1), ("note", 1), ("guide", 2)
]
```

A higher revision replaces the previous vector at its release time. A
null vector deletes an ID. Missing availability excludes a revision.
Search orders visible rows by inner product, breaking ties by document ID.
Normalize both sides for cosine similarity.

## How it works

Each winning revision has a visibility window. In memory, a centered interval tree stores
each live vector once and visits only one path for a given cutoff. The
engine scores all visible documents and maintains a bounded heap. It
returns exact results even if every top-scoring archived vector was later
deleted. On disk, the Rust scanner groups queries by cutoff and scores
up to eight at once while preserving the order of every floating-point
sum. The two indexes use the same ranking and row provenance. Both are
immutable. Build a new index when the corpus changes.

For 2,048 documents with 64 revisions each and 384 dimensions, a batch of
96 top-ten queries took **108 ms** on one CPU thread, versus **240 ms**
for a binary search per document followed by identical scoring. Building
the tree took 750 ms. With short histories the advantage shrank or reversed.
[Workloads, controls and all timings](benchmarks/retrieval.md)

| Task | Starting point |
| --- | --- |
| Evaluate a RAG retriever | [Trace format, recall gates and reports](docs/retrieval.md) |
| Replay a corpus larger than RAM | [Archive design, verification and lifecycle](docs/archive.md) |
| Measure memory and throughput | [Disk](benchmarks/disk.md), [trace](benchmarks/trace.md) and [scanner](benchmarks/scan.md) benchmarks |
| Inspect a working ML example | [MiniLM, NumPy and Faiss](examples/sklearn_history/README.md) |
| Review exact retrieval | [Window construction, proof and costs](docs/retrieval-design.md) |
| Prevent leakage in feature tables | [Python, Polars and the Parquet audit CLI](docs/joins.md) |
| Query separate event and knowledge times | [Persistent segment tree](docs/design.md) |
| Inspect test coverage and reproduce long runs | [Verification](docs/verification.md) |

## How we checked the implementation

Two versions of the scanner and archive builder each replayed
[all 134,217,728 histories in a nine-slot model](docs/verification.md#exhaustive-archive-model).
A Python reference independently reconstructed every ranked list. Both
implementations agreed on all 722,686,464 returned hits. The model
covers three release ticks, tombstones, ties and unknown availability.
Separate checks exercise floating-point limits and
[archive compatibility across four Python versions](docs/verification.md#reading-archives-across-python-versions).

## Development

```sh
cargo test --locked --release
python -m pip install '.[test,bench]'
python -m pytest -q
```

The default tests run offline after installation. The
[MIT license](LICENSE) covers the project. External models and source
archives retain their own licenses.
