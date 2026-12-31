# Can a faster search find better duplicates?

[Inspect the rollout](https://kenchengkc.github.io/temporal-correctness/quora.html)
or [use your own MLflow exports](../../docs/compare.md#measure-ranking-quality-and-latency).

**Follow-up** [Why 105 duplicates disappeared, two fixes and a test on twelve Stack Exchange forums](RERANK.md).

We searched **522,931 questions** for duplicates of each of the
10,000 test queries in [BEIR Quora](https://huggingface.co/datasets/BeIR/quora).
The baseline scores every document with Faiss inner product. The challenger
searches 256 of 2,048 partitions and reranks its 50 candidates with a small
bonus for words shared with the question.

| Test result | Recall@10 | MRR@10 | nDCG@10 |
| --- | ---: | ---: | ---: |
| Exhaustive vector search | 0.95029 | 0.86734 | 0.87550 |
| Partitioned search before reranking | 0.94941 | 0.86676 | 0.87483 |
| Partitioned search after reranking | 0.95199 | 0.87062 | 0.87783 |

The approximate search by itself lost quality. Reranking more than
recovered the difference in the averages. For individual queries, nDCG
improved on 838 and declined on 649. This score rewards putting the
labeled duplicates near the top. Recall counts the fraction of all
labeled duplicates returned. MRR looks only at the first one.

### Where did the losses go?

The challenger lost every relevant result on 22 queries and gained
a first hit on 42 others. Looking at all relevant results revealed
**115 lost documents across 107 queries**. Search missed 10 of them.
The other 105 reached the top 50 and disappeared in final selection.
Widening the candidate search alone would leave that second problem.

In the report, choose **Same first rank, lost label**. The first
relevant result stayed at the same rank on 72 of those 107 queries.
Even the recall score can stay flat if one duplicate replaces another.
The report counts each lost document once per query. It retains priority
examples for browsing and scores the complete roster.

## How much search fits in 10 ms?

We set two rollout checks. Mean nDCG must hold steady or improve, and
95% of the recorded retriever calls must finish within 10 ms. The first
configuration passed the quality check and failed the latency check in
all eight trials. We then tried the next smaller search depth in the
[development sweep](develop.jsonl), keeping the reranking weight fixed.

| Search | Retriever p95 | Full request p95 | Recall@10 | nDCG@10 | Queries losing all hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| [256 partitions](quality.json) | 10.087–13.342 ms | 13.436–19.576 ms | 0.95199 | 0.87783 | 22 |
| [128 partitions](followup.json) | 8.219–9.325 ms | 11.666–13.165 ms | 0.95086 | 0.87699 | 31 |

These ranges are the two orders with the isolated encoder, compact
traces and a flush every 200 requests. [Open the 128-partition report](https://kenchengkc.github.io/temporal-correctness/budget.html).
It passed both gates in both orders. The outer request clock includes
more tracing work and exceeded 10 ms. With 128 partitions, 26 of the
131 lost documents were absent from the candidate pool. The paired
95% interval for the nDCG difference from exhaustive search spans zero
(−0.00018 to +0.00312). Treat this as an exploratory latency tradeoff.
It uses the same test queries as the earlier runs.

### Cost of scoring the logs

Each comparison evaluated 10,000 pairs and verified the document
archive. Full evaluation scanned 522,931 documents for each exact
reference ranking. With `--judged-only`, the evaluator still validated
revisions and cutoffs but skipped the 5.23 billion vector comparisons.
Every shared field agreed in all 10,000 rows in each trial.

| Logged pair | Full comparison | Judged only |
| --- | ---: | ---: |
| 256 partitions, trial D1 | 209.44 s | 11.64 s |
| 128 partitions, trial E1 | 208.69 s | 11.90 s |

Both measurements ran the faster mode first, with a batch size of 512,
a 500-example HTML cap and full JSONL output. The machine was a shared
Apple M5. This measures offline evaluation separately from serving.
The full report also shows exact overlap. Faiss scores in single
precision and the reference accumulates in double precision with an
explicit tie break. Even the two exhaustive searches can disagree
near the cutoff.

## How the study works

- The [official split](https://huggingface.co/datasets/BeIR/quora-qrels)
  gives 5,000 development and 10,000 test IDs. We chose settings using
  development labels only. The test set contains 9,999 distinct question
  texts. One also occurs in development. The
  [encoder's training data](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  include Quora triplets. This is a comparison of two retrieval systems
  using the same encoder. It cannot establish generalization to unseen text.
- We used one static snapshot at tick 0 with revision 1 for every
  document. These are conventions for a corpus without version history.
  For a changing corpus, see the [release study](../sklearn_history/ROLLOUT.md).
- MiniLM produces unit vectors of 384 coordinates. We encoded the corpus
  in length-sorted batches of 16 and restored input order. The live worker
  embeds each individual question and checks the vector against the
  reference after each request. Both systems search for 50 candidates and
  return 10. Each Faiss index runs on one CPU thread.
- [Development](develop.py) sweeps the number of partitions searched
  and five lexical weights. For the challenger we chose the highest
  development nDCG among the partitioned configurations. The new score
  is cosine similarity plus 0.1 times the Jaccard similarity of two sets
  of case-folded word tokens. Jaccard is the size of the intersection
  divided by the size of the union. Ties keep candidate order.
- The [audit](audit.py) checks each score against the original returns
  and labels. The 95% paired bootstrap interval for the nDCG change was
  +0.00070 to +0.00393, resampling query IDs with replacement 2,000
  times using seed 42. This measures variation across queries under an
  independence assumption. It excludes hardware and model uncertainty.
  Unlabeled documents get zero gain. Some questions have more than ten
  positives, which caps achievable recall.

## Reproduce

Use sibling checkouts of this repository and
[MLflow Trace Archival Benchmark](https://github.com/kenchengkc/mlflow-trace-archive-bench).
The server uses a separate Python environment with the pinned driver,
and needs [local PostgreSQL](https://github.com/kenchengkc/mlflow-trace-archive-bench/blob/main/CONTRIBUTING.md#install-postgresql).
Keep several GB free for the indexes, logs and temporary database. Use
trusted local files, especially for the native Faiss index.

From the Revision Index root, use Python 3.13 and Rust 1.89+.
On Linux, install the CPU wheel of Torch 2.8.0 first.
The build verifies the BEIR ZIP and model files by SHA-256.
Only the first preparation step requires downloads after installation.

```sh
python3 -m venv .venv-quora
. .venv-quora/bin/activate
python -m pip install . -r examples/sklearn_history/requirements.txt \
  faiss-cpu==1.16.1 mlflow-skinny==3.18.0
ri="$PWD"
d="$ri/quora-run"
cache="$ri/.replay-cache"
python -m examples.quora.prepare "$d" --cache "$cache"
python -m examples.quora.develop "$d" --cache "$cache" > "$d/develop.jsonl"
```

Start with a small subset of the development roster. Change `roster`
to `"$d/test.jsonl"` and use a new `trial` directory for a full run.
Each invocation starts its own database and fresh MLflow experiment.

```sh
head -n 12 "$d/dev.jsonl" > "$d/pilot.jsonl"
roster="$d/pilot.jsonl"
trial="$d/pilot"
(
  cd "$ri/../mlflow-trace-archive-bench"
  MLFLOW_ENABLE_TELEMETRY=false .venv/bin/python -m bench.reads.live_study \
    "$roster" --out "$trial" -- env PYTHONPATH="$ri" \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    "$ri/.venv-quora/bin/python" -m examples.quora.live "$d" "$roster" \
    --cache "$cache" --probes 256 --weight 0.1 --flush-every 200
)
revision-compare "$d/docs.ri" "$roster" --archive --verify --batch-size 512 -k 10 \
  --baseline "$trial/baseline.jsonl" --challenger "$trial/challenger.jsonl" \
  --retriever retrieve --candidate-span search --metrics \
  --max-ndcg-drop 0 --max-p95-ms 10 --html-limit 500 \
  --html "$trial/report.html" --jsonl "$trial/changes.jsonl" > "$trial/summary.json"
```

Exit 1 preserves the report when a gate fails. The 10 ms limit is an
example budget on the inclusive retriever span. For the complete test
split, run the independent check after the comparison.

```sh
python -m examples.quora.audit "$trial" "$trial/changes.jsonl" --cache "$cache"
```

The [trace study](https://github.com/kenchengkc/mlflow-trace-archive-bench/blob/main/results/retrieval/live.md)
describes the logging variants, clock boundaries and archival checks.
Use `--probes 128` for the follow-up, or add `--challenger-first` to invert
the order. The two hosted reports show trials D1 and E1, which both
ran the challenger first. E1 illustrates `--judged-only`. Use fresh
output paths when repeating a comparison.
Exact ties and floating-point differences can change individual results
across builds. Retain your own trial directory for investigation.
