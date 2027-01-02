# Revision Index

[![Verify](https://github.com/kenchengkc/temporal-correctness/actions/workflows/verify.yml/badge.svg)](https://github.com/kenchengkc/temporal-correctness/actions/workflows/verify.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-006456)](LICENSE)

**What was known, and when?**

Data gets revised, filed late and indexed later still. Revision Index replays
a search or a decision with only what had arrived by that moment. It is a
[Rust index](src/retrieval.rs) with a Python API and a command line.

In one replay of 30 questions, Faiss found **all 150** of the best matches in
its index. We had held back 52 new embeddings. Measured against everything
already published, it found **115 of 150**. The late embeddings explained all
35 misses.

**[See the three replays](https://kenchengkc.github.io/temporal-correctness/)** · [Explore 210 archived queries](https://kenchengkc.github.io/mlflow-trace-archive-bench/retrieval/) · [Use your own logs](docs/retrieval.md#input-contract) · [Run in CI](docs/retrieval.md#run-it-in-ci) · [Contribute](CONTRIBUTING.md)

## Diagnose three missing hits

`revision-replay` traces each lost hit to the pipeline stage that dropped it.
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

Open `diagnosis.html`. **Published** ranks the document versions current at
query time. **Searchable** ranks only those whose embeddings were ready.
The run recovered three of six published hits. Each query lost one hit
for a different reason.

| Query | Missing result | What happened |
| --- | --- | --- |
| `q1` | `note` revision 1 | Final selection dropped the note from the candidate list. |
| `q2` | `faq` revision 1 | Candidate search missed a ready vector. |
| `q3` | `guide` revision 2 | The query ran at tick 6, after publication at 4 and before embedding at 7. |

Replace `--html diagnosis.html` with `--backfill plan.jsonl` to generate a
[repair plan](docs/diagnosis.md). Only `guide` appears. To test a CI gate,
replace the HTML option with `--min-recall 0.95`. The command exits 1
because published recall is 50%.

## Compare two retrievers before rollout

On 210 questions, changing Faiss indexes improved published overlap from
981 to 983 hits. It also lost the first labeled result on three releases.
[Inspect those queries](https://kenchengkc.github.io/temporal-correctness/rollout.html)
or [reproduce the study](examples/sklearn_history/ROLLOUT.md).

Try the same check on the small fixture. Both runs recover three of six
published hits. The challenger gains the note on `q1` and loses it on
`q2`, so the command exits 1 and writes the evidence.

```sh
d=examples/retrieval
revision-compare "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --baseline "$d/served.jsonl" --challenger "$d/challenger.jsonl" \
  --readiness "$d/ready.jsonl" --max-recall-drop 0 --max-target-losses 0 \
  --html review.html
```

[Set rollout limits, export per-query changes or cap the report size](docs/compare.md).
In a [million-query benchmark](benchmarks/rollout.md), both synthetic
runs scored 99%. The paired check caught all 10,000 lost targets.

If either log is incomplete, [check what the missing calls could change](docs/coverage.md).
`revision-coverage` bounds the score difference and p95 latency, then lists
which requests need another look.

### Would you ship a faster duplicate search?

On 10,000 [BEIR Quora queries](examples/quora/), searching part of a
522,931-document index and reranking the candidates improved nDCG@10
from 0.8755 to 0.8778. The first relevant rank still concealed 72
queries that lost a labeled duplicate. Of 115 lost documents, 105
reached the candidate pool. The final selection dropped them.

[Replaying those 105 losses](examples/quora/RERANK.md) exposed a word
overlap bonus large enough to displace close paraphrases. Restricting
reranking to the first ten [recovered all 105](https://kenchengkc.github.io/temporal-correctness/retention.html)
but blocked 124 useful promotions. Allowing promotions with a score
margin recovered [89 on Quora](https://kenchengkc.github.io/temporal-correctness/rerank.html)
and improved recall and ranking quality on both Quora and
[twelve Stack Exchange forums combined](https://kenchengkc.github.io/temporal-correctness/forums.html).
Use `--same-candidates` to count recoveries, new losses and promotions separately.

[Inspect the real MLflow calls](https://kenchengkc.github.io/temporal-correctness/quora.html)
or [run the quality and latency checks](docs/compare.md#measure-ranking-quality-and-latency).
Use `--judged-only` when you need relevance scores and trace timings
without an exhaustive search against the corpus.

### Check whether an answer used the evidence

A passage can survive ranking and still disappear from the answer.
[`revision-answers`](docs/answers.md) follows a reviewed source through search,
ranking, the generator context and the final citations. Compare two MLflow
exports in CI to catch a lost citation, a missing answer clause or a question
the system should have declined. The [financial filing study](https://github.com/kenchengkc/the-financial-document-retrieval-engine/blob/main/docs/evaluations/answer_replay.md)
uses this check on real SEC disclosures. [Try four recorded questions offline](docs/answers.md#replay-four-filing-questions).

[Review citations in your browser](https://kenchengkc.github.io/temporal-correctness/claims.html).
Compare the same claim against two passages, or open a prepared FDRE review
file and export verdicts for the [support check](docs/answers.md#check-whether-the-citation-supports-the-claim).
Even a supported answer can miss the question. [Try the same answer against two questions](https://kenchengkc.github.io/temporal-correctness/claims.html#answers)
and [check for regressions](docs/answers.md#check-whether-the-answer-addresses-the-question)
when a new version drops a useful answer or starts answering a different question.

### Start from MLflow

Already logging retrieval spans? Replace the `--run` and `--candidates`
options in the first `revision-replay` example with `--mlflow "$d/traces.jsonl" --retriever retrieve --candidate-span search`.
Search the offline report by trace ID to find the query and both calls.
The reader works without a tracking server or the MLflow package.

Query identity matters. Reusing the latest result for each repeated prompt
in the study below would assign **313 future hits** to earlier queries.
[Replay the archived traces and check the alignment in Polars](docs/mlflow.md).

## A delayed batch in Faiss

The result above comes from 30 questions replayed across seven scikit-learn
releases with MiniLM and Faiss. The 52 delayed embeddings belong to the last
release. Published recall there fell to 76.7% while searchable recall
stayed at 100%.

[![The release chart and the effect of restoring 15 embeddings](https://raw.githubusercontent.com/kenchengkc/temporal-correctness/05aa1ad2257be1af3a9e7c7910133b3330ad4602/preview.png)](https://kenchengkc.github.io/temporal-correctness/faiss.html)

[Open the report](https://kenchengkc.github.io/temporal-correctness/faiss.html) or
[download the original offline copy](https://github.com/kenchengkc/temporal-correctness/raw/05aa1ad2257be1af3a9e7c7910133b3330ad4602/report.html).
Select **1.7.2** and move the slider to **15**. Restoring those embeddings
recovered 143 of 150 exact hits, but the same questions chose them. We rebuilt
the index after each repair. With each question held out in turn, 15 repairs
recovered 134. [Reproduce the experiment](examples/sklearn_history/FAISS.md).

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

[Move the decision clock](https://kenchengkc.github.io/temporal-correctness/filings.html),
[replay 5,701 filings](examples/filing_clocks) or [audit your own data](docs/bounds.md).
The Rust algorithm finds how many source revisions can win and whether
a particular claim is certain, ambiguous or impossible.

## Replaying revised data

A model trained on the latest payroll numbers sees a different history
than a model running at the time. In [60 years of US payroll data](examples/payroll),
later estimates reversed the sign of three-month growth for **41 of 720**
periods. Comparing only the first and last snapshots would miss 11 of them.

The [Rust window operator](src/windows.rs) computes rolling features from
the revisions available at each decision. Its [Polars interface](docs/windows.md)
matched **1,075,680** direct calculations from the original workbook.
The [nearest-event join](examples/filing_pairs)
replays 4,689 SEC filing pairs and shows where a backward join picks a
different quarter. A seven-day limit leaves 301 distant matches empty.

## Work offline

Each replay is a single HTML file that makes no network requests. Download the
[GDP releases](https://github.com/kenchengkc/temporal-correctness/raw/refs/heads/main/docs/replay.html),
[filing clock](https://github.com/kenchengkc/temporal-correctness/raw/refs/heads/main/examples/filing_clocks/replay.html) or
[Faiss report](https://github.com/kenchengkc/temporal-correctness/raw/05aa1ad2257be1af3a9e7c7910133b3330ad4602/report.html).

## Guides

| Task | Start here |
| --- | --- |
| Understand historical top-k search | [Visibility windows and the interval tree](docs/retrieval-design.md) |
| Evaluate a corpus larger than RAM | [Disk archives and streaming replay](docs/archive.md) |
| Read embeddings from Polars or Arrow | [Parquet inputs](docs/parquet.md) |
| Build ML features without future data | [Point-in-time joins](docs/joins.md) · [Rolling features](docs/windows.md) · [Lineage audit](docs/audit.md) |
| Inspect the evidence | [Benchmarks](benchmarks/README.md) · [Correctness checks](docs/verification.md) |

The [MIT license](LICENSE) covers the code. External data and models
retain their own licenses.
