# What knocked 105 duplicates out of the top ten?

A duplicate detector searches for 50 similar questions and returns ten.
The original [Quora experiment](README.md) found 115 relevant results
that exhaustive search had returned and the challenger lost. Search missed
ten. This investigation starts with the other **105**, the ones we found
and then threw away.

**To keep all 105**, use `--paired-rerank --preserve-top-k`. With
batched trace export it recovered every original loss, improved
nDCG@10 on both datasets and stayed under 10 ms at p95 in both
serving orders. **For higher recall**, allow promotions with
`--paired-rerank` alone. This recovered 89 of 105. It also let
new duplicates into the first ten, at the cost of some new losses.

[Inspect all 105 recoveries](https://kenchengkc.github.io/temporal-correctness/retention.html)
or [try the same rule on CQADupStack](https://kenchengkc.github.io/temporal-correctness/retention-forums.html).
Select **Allow promotions** for the guarded comparison.
The reports include 500 example queries each. All scores use the full test splits.

**For a 10 ms retrieval budget**, see [how to keep the index in RAM](RESIDENCY.md).
The live example now reads the candidate vectors from Faiss. On a host
with enough lockable memory, add `--lock-index` to both serving orders.
On the merged MLflow server, the worst retrieval p95 across three rounds
was 5.790 ms. [Review the timings, failures and SQL and SDK checks](https://github.com/kenchengkc/mlflow-trace-archive-bench/blob/main/results/retrieval/coverage.md#keeping-retrieval-under-10-ms).

## Replaying the cut

[Replay both search depths](diagnose.py) with the original vector index.
The program recomputes every candidate score and the word overlap from
the source titles. It rejects changes to the candidate or final ordering
at either depth. The same 105 query and document pairs disappeared
from 97 queries at both 128 and 256 partitions. Every one started in
the first ten candidates.

| Original vector rank | 1–7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: |
| Relevant results dropped | 16 | 12 | 26 | 51 |

The old score added 0.1 times Jaccard similarity to the vector score.
Jaccard divides the number of shared words by the number of distinct
words in either question. A short title repeating the query's phrasing
can beat a more detailed paraphrase.

For each displaced result, compare it with the lowest-scoring newcomer
in the final ten. In all 105 cases the newcomer's extra word bonus
overcame its vector deficit. The median vector advantage of a displaced
result was 0.0102, and its median bonus disadvantage was 0.0217.
Seventy ended up in position 11 or 12. One tied the final cutoff and
lost on the stable input order. The last new entrant and the result
at rank 10 can be different documents.

For example, on query `2096`, candidate `2097` fell from rank 10 to 13.
It led newcomer `96881` by 0.02067 on vector similarity, but the word
bonus went the other way by 0.05111. Widening search could never
recover this loss while the candidate order and those scores stayed fixed.

## Two ways to protect the first ten

[The ranker](rerank.py) uses the same query embedding and the same 50
candidates. It needs no second model. Each candidate gets this score.

```text
cosine(query, candidate)
+ 0.15 × coverage
− 0.40 × mean cosine to the other candidates
− 0.05 if the candidate started below rank 10
```

1. **Count distinct query terms.** Remove terms that occur in at least
   5% of the corpus. Divide the number of remaining query terms found
   in the candidate by the larger of five and the number of remaining
   terms. Extra words in the candidate no longer dilute the match.
   Each word contributes at most 0.03.
2. **Discount generic candidates.** An item similar to most of the pool
   gets less credit. We compute the mean with one sum of unit vectors
   and one dot product per candidate, excluding the item itself.
3. **Require a margin.** A candidate from below tenth place has to
   overcome 0.05 before it displaces a top-ten candidate. Ties keep
   the original order. A single word alone cannot overcome that margin.
4. **For guaranteed retention**, use `--preserve-top-k`. Compute the
   same signals on all 50 candidates, then sort only the original ten.
   This guarantees the original membership and prevents promotions
   from below rank ten. It cannot recover relevant documents missed
   by search.

### Choosing the settings

We explored word weighting, margins and local similarity on 5,000
Quora development questions. The [final sweep](tune.py) evaluates
48 combinations at 128 probes. We favored settings that cut losses
of relevant top-ten candidates by at least 90% while keeping mean recall
at least as high as Jaccard. Among those, the chosen setting had the
highest mean nDCG, a measure that rewards earlier relevant results.

| Development comparison | Recall@10 | nDCG@10 | Drops | Promotions |
| --- | ---: | ---: | ---: | ---: |
| Original Jaccard | 0.95109 | 0.87678 | 42 | 59 |
| New score without margin | 0.95875 | 0.88983 | 88 | 162 |
| Without query coverage | 0.94862 | 0.87848 | 3 | 4 |
| Without local similarity | 0.95012 | 0.88375 | 2 | 17 |
| All three terms | 0.95460 | 0.88782 | 3 | 53 |

The highest average score in this table comes with 88 dropped results.
We selected a more conservative setting to address the original failure.
We fixed the scoring rule before evaluating the second dataset.

## What changed on the test splits?

Both sides saw exactly the same ordered list of 50 document revisions
for each query. Quora used 128 partitions, so the Jaccard baseline here
is the [earlier 10 ms configuration](README.md#how-much-search-fits-in-10-ms).
On CQADupStack we searched 457,199 titles across twelve separate
indexes. A question could only match a document from its own forum.

| Test split and selection | Recall@10 | nDCG@10 | MRR@10 | Drops | Promotions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quora · Jaccard | 0.95086 | 0.87699 | 0.86999 | 105 | 124 |
| Quora · guarded | **0.95316** | **0.88714** | **0.88087** | 36 | 100 |
| Quora · reorder only | 0.94837 | 0.88556 | 0.88040 | 0 | 0 |
| CQADupStack · Jaccard | 0.43163 | 0.31926 | 0.30768 | 161 | 145 |
| CQADupStack · guarded | **0.43705** | **0.32382** | **0.31180** | 141 | 190 |
| CQADupStack · reorder only | 0.43268 | 0.32229 | 0.31103 | 0 | 0 |

A drop is a labeled duplicate in the initial ten that failed to make
the final ten. A promotion came from ranks 11–50. Each count refers to
one query and document pair. Recall averages the fraction of labeled
duplicates found per query. MRR averages the reciprocal of the first
relevant rank, with zero for a miss.

- **Quora.** Of the [original 105 pairs](diagnosis.json), the guarded
  rule recovered 89 and still missed 16. It dropped 20 different pairs,
  leaving 36 drops in total. It kept 39 old promotions, gave up 85
  and found 61 new ones. That amounts to **45 more labeled results**
  across 10,000 questions. Query `2096` is one of the 16 remaining misses.
  Reordering only the first ten recovered all 105, including `2097`
  at rank 10, but gave up all 124 promotions and reduced recall.
- **CQADupStack.** The same guarded rule recovered 108 of 161,
  still missed 53 and dropped 88 others. It kept 42 promotions and
  found 148 new ones. That gives **65 more labeled results** across
  13,145 questions. Recall rose in all twelve forums. nDCG rose in
  nine, with declines in Android (−0.00088), Programmers (−0.00140)
  and Webmasters (−0.00978).

### How certain are the gains?

These are paired changes from Jaccard to guarded. We resampled queries
with replacement 2,000 times (seed 42) and took the 2.5th and 97.5th
percentiles of the mean change. Each query has equal weight, so larger
forums contribute more. Running the same query again adds timing
observations only.

| Test split | Recall@10 change (95% interval) | nDCG@10 change (95% interval) |
| --- | ---: | ---: |
| Quora | +0.00230 [+0.00075, +0.00383] | +0.01015 [+0.00813, +0.01226] |
| CQADupStack | +0.00542 [+0.00315, +0.00761] | +0.00455 [+0.00281, +0.00634] |

The [development sweep](tune.json) and [test audit](rerank-quality.json)
include the chosen coefficients, all 105 outcomes and per-forum scores.
The original Quora failures informed the design. CQADupStack tests
transfer of the **ranking rule**. The [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2#training-data)
lists Quora and Stack Exchange training data, so neither test establishes
generalization to material the encoder has never seen. These scores
measure labeled duplicate retrieval using titles only.

### Did it fit in 10 ms?

The final experiment batched trace export with one worker. We ran
each rule twice, reversing which system served its entire roster
first. The timer includes live encoding, search, scoring and recording
the returned documents. Each p95 must be strictly below 10 ms.

| Test split and selection | Jaccard served first | New rule served first |
| --- | ---: | ---: |
| Quora · reorder only | 7.060 ms | 7.199 ms |
| CQADupStack · reorder only | 6.192 ms | 6.799 ms |
| Quora · guarded | 5.674 ms | **13.147 ms** |
| CQADupStack · guarded | 6.483 ms | 6.813 ms |

The guarded rule missed once in these four trials. The interactive
reports show Q11 and S5 for guarded and Q13 and S7 for reorder only.
With the default exporter, a matched guarded pair passed on both
datasets, but earlier Quora trials reached 24.545 ms. Batching also
increased time waiting for trace exports between blocks of requests.
See the [full MLflow trial log](https://github.com/kenchengkc/mlflow-trace-archive-bench/blob/main/results/retrieval/live.md#verify-a-reranker)
for all 22 complete trials, the rejected attempt, outer request p95s
and flush costs on this shared machine.

## Reproduce the diagnosis

Follow the [original setup](README.md#reproduce). Use the same model,
Quora matrix and roster. Keep `d`, `cache` and `ri` from that shell.
The original paired runs D1 and E1 come from the
[MLflow trace study](https://github.com/kenchengkc/mlflow-trace-archive-bench/blob/main/results/retrieval/live.md#reproduce-on-beir-quora).
Point `work` to their parent directory. The diagnosis needs the raw
application rankings as well as the prepared data.

```sh
python -m examples.quora.diagnose "$d" "$work/d1" "$work/e1" \
  --cache "$cache" > "$work/diagnosis.json"
python -m examples.quora.tune "$d" --cache "$cache" > "$work/tune.json"
```

## Reproduce the paired trials

The new study also works without any prior traces. The second dataset is
[BEIR CQADupStack](https://github.com/beir-cellar/beir#beir-datasets).
The checksummed archive is about 5.3 GB. Allow at least 15 GB of free
space for both prepared corpora, logs and temporary database. The
loader reads the ZIP in place. It uses question titles only. Each of
the twelve forums has its own exact Faiss index and its own common
terms. Query and document IDs include the forum. The Quora arms both
search 128 partitions of the same approximate index.

```sh
stack="$ri/stack-run"
python -m examples.quora.prepare "$stack" --dataset cqadupstack --cache "$cache"
work=$(mktemp -d)
bench="$ri/../mlflow-trace-archive-bench"
```

Use the sibling project's driver environment and local PostgreSQL as
in the [original study](README.md#reproduce). Run from the Revision
Index root in the activated model environment. The forum loader uses
the test split to identify queries. Neither scorer uses relevance labels.
Only run programs you trust with the local benchmark driver.

```sh
pair() {
  dir="$1"
  queries="$2"
  result="$3"
  shift 3
  (
    cd "$bench"
    MLFLOW_ENABLE_TELEMETRY=false .venv/bin/python -m bench.reads.live_study \
      "$queries" --out "$result" -- env PYTHONPATH="$ri" OMP_NUM_THREADS=1 \
      MLFLOW_ASYNC_TRACE_LOGGING_MAX_SPAN_BATCH_SIZE=600 \
      MLFLOW_ASYNC_TRACE_LOGGING_MAX_WORKERS=1 \
      OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      "$ri/.venv-quora/bin/python" -m examples.quora.live "$dir" "$queries" \
      --cache "$cache" --weight 0.1 --paired-rerank --flush-every 200 "$@"
  )
}
head -n 12 "$d/dev.jsonl" > "$work/small.jsonl"
pair "$d" "$work/small.jsonl" "$work/pilot" --probes 128
```

Expect 24 traces and 72 cleared spans. Keep the single export worker
when using large batches. The first full attempt with ten workers
lost spans. Run the following sequentially to test the retention
guarantee. To allow promotions, omit `--preserve-top-k` on all four
lines and use fresh output paths.

```sh
pair "$d" "$d/test.jsonl" "$work/qa" --preserve-top-k --probes 128
pair "$d" "$d/test.jsonl" "$work/qb" --preserve-top-k --probes 128 --challenger-first
pair "$stack" "$stack/test.jsonl" "$work/sa" --preserve-top-k --dataset cqadupstack
pair "$stack" "$stack/test.jsonl" "$work/sb" --preserve-top-k --dataset cqadupstack --challenger-first
(
  cd "$bench"
  .venv/bin/python -m bench.reads.paired_rerank \
    --pair "$work/qa" "$work/qb" --pair "$work/sa" "$work/sb" --max-p95-ms 10
)
```

The paired verifier tests a strict latency bound in each order. The
comparison below uses the inclusive CLI limit and checks ranking
quality. Its `--same-candidates` option compares all 50 document IDs,
revisions and positions for every query. Use `--judged-only` here because
the reference archive contains all forums but each live forum search
sees only its own documents. The report counts labeled duplicates and
does not compute global vector overlap.

```sh
score() {
  dir="$1"
  trial="$2"
  result_code=0
  shift 2
  revision-compare "$dir/docs.ri" "$dir/test.jsonl" --archive --verify --batch-size 512 \
    -k 10 --baseline "$trial/baseline.jsonl" --challenger "$trial/challenger.jsonl" \
    --retriever retrieve --candidate-span search --judged-only --same-candidates \
    --max-ndcg-drop 0 --max-p95-ms 10 --jsonl "$trial/changes.jsonl" \
    --html "$trial/report.html" --html-limit 500 > "$trial/summary.json" || result_code=$?
  [ "$result_code" -le 1 ] || return "$result_code"
  python -m examples.quora.audit "$trial" "$trial/changes.jsonl" --paired-rerank \
    --cache "$cache" "$@" > "$trial/audit.json" || return 2
  return "$result_code"
}
score "$d" "$work/qa" --diagnosis examples/quora/diagnosis.json
score "$d" "$work/qb" --diagnosis examples/quora/diagnosis.json
score "$stack" "$work/sa" --dataset cqadupstack
score "$stack" "$work/sb" --dataset cqadupstack
```

Exit 1 from the comparison writes a valid report with a failed check.
Inspect `failures` in each summary. The Quora calls check the identity
of the original losses against the published diagnosis. You can also
pass your own replay to `--diagnosis`. A different set of query and
document pairs aborts the audit even
if the counts agree. Rerun a comparison using new output paths.
