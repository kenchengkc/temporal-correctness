# Would you ship this retriever?

[Open a comparison of two Faiss indexes](https://kenchengkc.github.io/temporal-correctness/rollout.html).
The new index recovered two more published hits overall. Filter by
**Target losses**. The old index returned `LocalOutlierFactor` first on
three releases where the new one missed it entirely.

## Try a failing check

From the repository root, install with `python -m pip install .` in a
Python 3.11+ environment with Rust 1.89+. This fixture needs no server,
model download or API keys.

```sh
d=examples/retrieval
out=$(mktemp -d)
revision-compare "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --baseline "$d/served.jsonl" --challenger "$d/challenger.jsonl" \
  --readiness "$d/ready.jsonl" \
  --max-recall-drop 0 --max-target-losses 0 \
  --html "$out/review.html" --jsonl "$out/changes.jsonl" \
  --by-snapshot "$out/snapshots.jsonl"
```

Expect **exit 1** with `"failures": ["max_target_losses"]`. View
`$out/review.html`. The retrievers tie on published hits (3/6), searchable
hits (3/5) and queries with a labeled result (1/3). The challenger gains
the note on `q1` but loses it on `q2`, just before deletion. On `q3`,
the latest guide was published but its vector was still pending.

## Compare your runs

If a run is missing requests, [measure the gaps](coverage.md) before
comparing. An empty result is an observed miss. A missing request leaves
its score unknown.

Use the [replay input formats](retrieval.md#input-contract). Both systems
must serve the **same query instances, corpus history, reference vectors
and readiness schedule**. Use a distinct ID for each occurrence of a
question. The historical cutoff is when the answer had to be possible.
For an embedding model migration, the exact overlap is relative to the
chosen reference space. Use relevance labels to assess whether results
actually help the user.

- The roster supplies `id`, `cutoff` and `vector`. Optional `snapshot`
  groups queries by release or cohort. Without it each cutoff is a group.
  Optional `relevant` lists acceptable document IDs.
- Each result line has an `id` and ordered `hits` with document `id` and
  `revision`. Supply exactly one result per query per side, in any order.
  Use `[]` for an actual empty result. Missing calls, duplicate pairs,
  extra queries and lists longer than k are errors.
- Pass `--baseline-candidates` and/or `--challenger-candidates` for the
  ordered pool before reranking. Every returned revision must occur in
  its pool. On a loss, `dropped` and a candidate rank show that the
  challenger retrieved the revision but discarded it before serving.
  A null `candidate_rank` means it was absent from the logged pool.
  If that field is absent, `missed` alone cannot distinguish candidate
  search from final selection. Gains describe the baseline's miss.
- Use `--readiness` for the first searchable tick of every published
  vector. With exact search this produces a second top k, including
  replacements when a higher-scoring vector was pending. It does not
  make an old revision valid again.
- Use `--parquet` for columnar query and document inputs. A [disk
  archive](archive.md) replaces the document input with `--archive`.
  Add `--verify` to check the whole archive first.

### Start from MLflow

[Export the two finished runs](https://github.com/kenchengkc/mlflow-trace-archive-bench/blob/main/results/retrieval/export.md)
from a trusted tracking server. Pass each projected JSONL file as
`--baseline` or `--challenger` and specify `--retriever retrieve`. Add
`--candidate-span search` when both logs include the candidate stage.
Use the exact names recorded by your application. The
[reader](mlflow.md) checks the logged query ID and cutoff even when
the runs happened days apart. Search the HTML for a trace or span ID.

## Measure ranking quality and latency

[Open a comparison of 10,000 instrumented searches per retriever](https://kenchengkc.github.io/temporal-correctness/quora.html)
or [reproduce the full pipeline](../examples/quora/).

Suppose A and C are both relevant. The baseline returns A, C and the
challenger returns A, D. The first relevant hit stays at rank one. If
the exact vector search returns A, B, both systems also match one of
its two hits. Yet the challenger lost half the relevant documents.

Add `--metrics` to score the binary labels in `relevant`. For example,
compare the same recorded calls on both sides to check your setup.
Substitute two different exports for a rollout.

```sh
d=examples/retrieval
revision-compare "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --baseline "$d/traces.jsonl" --challenger "$d/traces.jsonl" \
  --retriever retrieve --candidate-span search --metrics \
  --max-ndcg-drop 0 --max-p95-ms 25
```

The example recovers two of three targets in search and one in the
final results. Its timings come from instrumenting a small fixture.
The `metrics` object on stdout and in the HTML summary covers **all**
queries, even with `--html-limit`. Each query with at least one live
label counts equally in the averages. Only visible revisions earn
credit. A stale hit still occupies its rank. An empty response to a
judged query scores zero. Without a judged query the averages are null.

| Field on each side | What it measures |
| --- | --- |
| `recall` | Fraction of live relevant IDs returned in the top k |
| `mrr` | Mean reciprocal rank of the first relevant hit, with misses scoring zero |
| `ndcg` | Normalized discounted cumulative gain. Each relevant hit at rank r earns 1 / log₂(r + 1). Divide the sum by the ideal score for up to k live relevant IDs, even for a short response |
| `candidate_recall` | Fraction of live relevant IDs found anywhere in the candidate pool, or null without that pool |

`metrics.judged_queries` is the quality denominator. `metrics.regressions`
counts queries with a lower score on each measure. Comparing candidate
recall requires both pools. Use `--jsonl` to inspect each judged side's
`metrics`, including its `reciprocal_rank` and, when logged, the IDs and
ranks of `candidate_targets`. These include relevant documents outside
the exact vector top k. Python callers get the same per-query fields
with `iter_compare(..., metrics=True)`.

In each judged row, `lost_labels` lists the live relevant documents
returned only by the baseline. This catches a swap between two relevant
documents even when recall and the first relevant rank stay flat.
`metrics.lost_labels` counts these losses across queries. The same ID
lost on two queries counts twice. If challenger candidates are logged,
the summary separates documents missing from the pool from documents
dropped during final selection. Otherwise both counts are null.

`latency_ns` and `candidate_latency_ns` report the number of paired
calls (`queries`) and p50, p95 and p99 in integer nanoseconds. Each
stage includes queries with durations on **both** sides, even without
labels. Sort each side separately and take rank ⌈p × count / 100⌉,
starting at one. Without paired spans the percentiles are null. A
nested retriever can include candidate search time. Adding the two
durations would count that time twice.

### Isolate reranking from candidate search

Add `--same-candidates` when the two runs should differ only in final
selection. It enables `--metrics` and requires two candidate logs or a
candidate span. A different ID, revision, position or pool size stops
the comparison before it writes a report. This includes unjudged
queries and nonrelevant candidates.

```sh
d=examples/retrieval
revision-compare "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --baseline "$d/traces.jsonl" --challenger "$d/traces.jsonl" \
  --retriever retrieve --candidate-span search --same-candidates --judged-only
```

The example checks the same export twice. To compare real rollouts,
substitute different files for baseline and challenger. Start with the
first k candidates on each query, before either reranker ran. A document
can enter or leave the final list even if the first relevant hit stays put.

| Candidate rank | Baseline only | Both systems | Challenger only | Neither |
| --- | --- | --- | --- | --- |
| 1 through k | `newly_dropped` | Unchanged | `recovered` | `still_dropped` |
| Below k | `lost_promotions` | `retained_promotions` | `new_promotions` | Unchanged |

These fields count visible relevant documents. The summary contains
totals under `metrics.reranking`. Each JSONL row has the corresponding
IDs in candidate order under `reranking`. Counts are per query, so a
document lost for two queries counts twice. The baseline dropped
`recovered + still_dropped` of the first k, and the challenger dropped
`newly_dropped + still_dropped`. Check `lost_promotions` too. Restricting
the reranker to the first k candidates prevents every drop from those
positions but gives up every promotion from below k.

### Skip exact vector search on repeated evaluations

Use `--judged-only` when your decision depends on relevance labels
and latency. It enables `--metrics` and skips scoring the corpus
against each query. For example, run the two logged retrievers on
the same roster with one reusable [document archive](archive.md).

```sh
d=examples/retrieval
out=$(mktemp -d)
revision-archive build "$d/documents.jsonl" "$out/docs.ri" --dimension 2
revision-compare "$out/docs.ri" "$d/queries.jsonl" --archive --verify -k 2 \
  --baseline "$d/served.jsonl" --challenger "$d/challenger.jsonl" \
  --readiness "$d/ready.jsonl" --judged-only --max-target-losses 0 \
  --html "$out/review.html"
```

Expect exit 1 for the lost note on `q2`. The comparison checks each
returned revision at its cutoff and validates query vectors, log
coverage, candidate membership and any supplied readiness schedule.
`--verify` still reads the entire archive to check its integrity.
At least one query must have a live relevant document. Queries without
labels still count toward timing and invalid-hit checks.

The results omit `published` and `searchable` overlap, including in
snapshot summaries. Their Polars columns are null. Gates on published
or searchable overlap, including `--max-snapshot-drop`, require exact search.
Keep full comparisons for diagnosing approximate search errors or
delayed indexing. Python callers can pass `judged_only=True` to
`iter_compare`.

## Decide in CI

All limits are inclusive. A drop is an absolute difference, so `0.02`
permits a fall from 94% to 92%. Recall sums exact document **and revision**
matches across all queries, divided by the sum of reference list lengths.
A query with three reference hits contributes three slots even at k=5.
A regression is a query with fewer matches than before. A swap at the same
count can still change the returned documents.

| Option | What fails the check |
| --- | --- |
| `--max-recall-drop` | Overall published recall drops too far |
| `--max-searchable-drop` | Recall among searchable vectors drops too far |
| `--max-snapshot-drop` | Any snapshot's published recall drops too far. Requires `--by-snapshot PATH` |
| `--max-regressions` | Too many queries regress against the published ranking |
| `--max-searchable-regressions` | Too many queries regress against the searchable ranking |
| `--max-target-losses` | Too many queries go from a labeled hit to none |
| `--max-target-demotions` | Too many retain a hit but the first labeled hit moves down |
| `--max-ndcg-drop` | The reported mean nDCG falls by more than this absolute difference |
| `--max-p95-ms` | The challenger's retriever p95 exceeds this many milliseconds |

The last two limits enable `--metrics` automatically. Equality passes.
The nDCG limit compares the decimal values on stdout and requires a
judged query. The p95 limit uses the recorded nanoseconds before any
display rounding. It requires paired retriever spans for every query.

A target is eligible if its ID was live at the cutoff. Only a valid
revision earns credit. Rank starts at one and includes invalid slots.
Losses and demotions are counted separately. Candidate errors and
invalid baseline hits are diagnostic. An invalid **returned** challenger
hit always fails the rollout, even with no thresholds.

| Exit | Meaning |
| ---: | --- |
| 0 | All requested checks passed |
| 1 | At least one failed. Retain the reports as build artifacts |
| 2 | Invalid input, output conflict, or undefined gate. No new reports |

A recall gate needs a nonzero denominator, including in every group
it checks. Target gates need at least one eligible query. A group with no
searchable hits can still be compared on published recall. For example,
use `--max-searchable-regressions` to catch an individual searchable loss
that was invisible to published recall.

The HTML lists the first five failing snapshot labels in sorted order.
Select one to inspect its queries. The snapshot JSONL has the complete
list with a `failed` flag on each row. Expand **How to read this comparison**
to see the exact limits used in the run.

## Large runs

The [million-query benchmark](../benchmarks/rollout.md) measures both log formats.
The default command emits summary JSON on stdout. Use `--jsonl` to
stream the full evidence in roster order and `--by-snapshot` to write
one summary per group, sorted by label. Inputs can be out of order.
Temporary SQLite tables index result IDs, aggregate many groups and
order recorded durations for exact percentiles.
Use a private directory with space for the two logs and any candidate pools.
All output paths must be new files on filesystems supporting hard links.

HTML includes all queries unless you pass `--html-limit 100`. The limit
keeps the earliest examples at each priority, starting with invalid
challenger hits and lost targets. With `--metrics`, lost labels and lower
nDCG come next, followed by lower overlap, demotions and changed hits.
The gates, global counts and JSONL still cover the full roster. The
explorer's snapshot totals cover just the selected examples. The page
contains IDs, timings and returned revisions. Treat those as sensitive.
It makes no network requests and omits question text and embeddings.

For Python, exhaust `revision_index.compare.iter_compare` to check for
unexpected trailing rows. `summarize_changes` consumes the whole stream.

```python
from revision_index.compare import iter_compare, summarize_changes
from revision_index.replay import Query, Reference
from revision_index.retrieval import Document, VectorIndex

index = VectorIndex([Document("note", 1, 2, [1])], dimension=1)
changes = iter_compare(
    index,
    [Query("q", 3, [1], relevant=["note"])],
    k=1,
    baseline={"q": [Reference("note", 1)]},
    challenger={"q": []},
)
assert summarize_changes(changes)["target_losses"] == 1
```

## Check downstream cohorts with Polars

Install `python -m pip install '.[polars]'`. This example uses the
saved comparison. Substitute `iter_compare(...)` or the decoded
`--jsonl` rows to check your own data. Join additional cohort labels
on `query_id`, validating a one-to-one match. The adapter is eager.

```python
import gzip
import json
import polars as pl
from revision_index.polars import comparison_frame

with gzip.open("examples/sklearn_history/rollout.json.gz", "rt") as f:
    frame = comparison_frame(json.load(f)["queries"])
print(
    frame.group_by("snapshot")
    .agg(pl.col("published_before", "published_after").sum())
    .filter(pl.col("published_after") < pl.col("published_before"))
    .sort("snapshot")
)
```

This finds drops on 1.1.3 and 1.7.2. The frame preserves both trace IDs
and integer nanosecond durations. On real logs, filter on lost targets
and compare `baseline_duration_ns` with `challenger_duration_ns`.
Nested retriever spans can include candidate search time, so adding
the two durations can double count it. The fixture's times are simulated.

[Reproduce the Faiss comparison and VersionQA study](../examples/sklearn_history/ROLLOUT.md).
