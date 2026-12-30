# Revision Index

[![Verify](https://github.com/kenchengkc/temporal-correctness/actions/workflows/verify.yml/badge.svg)](https://github.com/kenchengkc/temporal-correctness/actions/workflows/verify.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-006456)](LICENSE)

**Find out why a search result went missing.**

Revision Index replays logged queries against the document revisions
current when each query ran. Use the [Python API](python/revision_index/replay.py)
or `revision-replay` CLI to catch stale results, trace lost hits to a pipeline
stage and fail CI when recall drops on a single release.

The [Rust index](src/retrieval.rs) computes two exact rankings in one pass.
**Published** ranks the current document versions. **Searchable** ranks
only those whose embeddings were ready at query time.

[Explore 210 archived queries](https://kenchengkc.github.io/mlflow-trace-archive-bench/retrieval/) · [Use your own logs](docs/retrieval.md#input-contract) · [Run in CI](docs/retrieval.md#run-it-in-ci) · [Contribute](CONTRIBUTING.md)

## Diagnose three missing hits

From the repository root, use a Python 3.11+ virtual environment with
Rust 1.89+ available to build the extension. The [example](examples/retrieval)
includes the vectors and logs.

```sh
python -m pip install .
d=examples/retrieval
revision-replay "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --readiness "$d/ready.jsonl" --candidates "$d/candidates.jsonl" \
  --run "$d/served.jsonl" --html diagnosis.html
```

Open `diagnosis.html`. The run recovered three of six published hits.
Each query lost one hit for a different reason.

| Query | Missing result | What happened |
| --- | --- | --- |
| `q1` | `note` revision 1 | Final selection dropped the note from the candidate list. |
| `q2` | `faq` revision 1 | Candidate search missed a ready vector. |
| `q3` | `guide` revision 2 | The query ran at tick 6, after publication at 4 and before embedding at 7. |

Replace `--html diagnosis.html` with `--backfill plan.jsonl` to generate a
[repair plan](docs/diagnosis.md). Only `guide` appears. To test a CI gate,
replace the HTML option with `--min-recall 0.95`. The command exits 1
because published recall is 50%.

### Start from MLflow

Already logging retrieval spans? Replace the `--run` and `--candidates`
options above with `--mlflow "$d/traces.jsonl" --retriever retrieve --candidate-span search`.
Search the offline report by trace ID to find the query and both calls.
The reader works without a tracking server or the MLflow package.

Query identity matters. Reusing the latest result for each repeated prompt
in the study below would assign **313 future hits** to earlier queries.
[Replay the archived traces and check the alignment in Polars](docs/mlflow.md).

## A delayed batch in Faiss

We replayed 30 questions across seven scikit-learn releases with MiniLM
and Faiss. We held back 52 embeddings in the last release. Faiss found
**150/150 searchable hits** on that release, but only **115/150 published
hits**. Delayed embeddings accounted for all 35 misses.

[![The release chart and the effect of restoring 15 embeddings](https://raw.githubusercontent.com/kenchengkc/temporal-correctness/05aa1ad2257be1af3a9e7c7910133b3330ad4602/preview.png)](https://github.com/kenchengkc/temporal-correctness/raw/05aa1ad2257be1af3a9e7c7910133b3330ad4602/report.html)

Open the [live replay](https://kenchengkc.github.io/mlflow-trace-archive-bench/retrieval/)
or [download the offline demo](https://github.com/kenchengkc/temporal-correctness/raw/05aa1ad2257be1af3a9e7c7910133b3330ad4602/report.html).
Select **1.7.2** and move the slider to **15**. Restoring
those embeddings recovered 143 of 150 exact hits, up from 115. We rebuilt
the index after each repair. With each question held out in turn, the
same budget recovered 134 hits. [Reproduce the experiment](examples/sklearn_history/FAISS.md).

Search quality can also change while published recall stays flat. On
[VersionQA](examples/versionqa.md), 25 questions had five pending targets
and five searchable alternatives. Raising Faiss HNSW `efSearch` from 5 to 10
improved searchable hits from **90 to 109 out of 125** on those questions.
Published hits stayed at zero. Both measures compare document IDs and
revisions with exact search. Neither measures answer quality.

## Which embeddings should we restore first?

In a [six-release simulation](examples/sklearn_history/TRANSFER.md), prioritizing
APIs from the previous release’s rankings beat random selection by 8.23
percentage points when the same questions recurred. With questions from
the target module held out, the edge fell to 0.75 points. Both estimates
use 15 repairs per release and average over ties.

Run the simulation and the [control for history size](examples/sklearn_history/SIZE_CONTROL.md)
from the repository root with Python 3.11+. Both replay the saved rankings
and queues offline without installation.

```sh
python -m examples.sklearn_history.transfer
python -m examples.sklearn_history.size_control
```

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
