# Replay retrieval traces from MLflow

A customer asks the same question before and after a policy edit. Both
answers cite `guide`. Was the second revision available the first time?
You need the **query instance, historical cutoff and returned revision**.
The question text and the time the evaluation was logged can both mislead.

For a live tracking server, [export a finished run](https://github.com/kenchengkc/mlflow-trace-archive-bench/blob/main/results/retrieval/export.md).
To test a rollout, [compare two runs on one roster](compare.md#start-from-mlflow).

## Find a missing result

From a checkout with Python 3.11+ and Rust 1.89+, run the following
commands in a virtual environment. The reader uses the standard library.
The Polars extra is for the analyses below.

```sh
python -m pip install '.[polars]'
d=examples/retrieval
revision-replay "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --mlflow "$d/traces.jsonl" --retriever retrieve --candidate-span search \
  --readiness "$d/ready.jsonl" --html traces.html --out traces.json
```

Open `traces.html`. Search for `q1` and expand **MLflow trace**. The
candidate list included `note` revision 1 at rank 2. It disappeared
during selection. For `q2` the search missed a ready result. For `q3`
the new guide was published at tick 4, queried at 6 and searchable at 7.
In all, the run recovered **3/6 published** and **3/5 searchable** hits.
Select **Searchable** to see the targets the system could have retrieved.

These three examples are [MLflow 3.18.0 SDK exports](../examples/retrieval/traces.jsonl)
of the same [candidate](../examples/retrieval/candidates.jsonl) and
[served](../examples/retrieval/served.jsonl) lists in reverse query order.
They use local test data. Trace times measure instrumentation of the example.

## Record a call

Keep the [document and query histories](retrieval.md#input-contract)
and record the revision **at retrieval time**. In an MLflow 3.18.0
application, a minimal [retriever span](https://www.mlflow.org/docs/latest/genai/concepts/span/)
for the first example can be written as follows.

```python
import mlflow
from mlflow.entities import Document

with mlflow.start_span(name="retrieve", span_type="RETRIEVER") as span:
    span.set_inputs({"query_id": "q1", "cutoff": 3})
    span.set_outputs([Document(id="guide", metadata={"revision": 1}, page_content="")])

trace = mlflow.get_trace(span.trace_id, flush=True)
if trace is None:
    raise RuntimeError("trace missing after flush")
with open("one-call.jsonl", "x", encoding="utf-8") as stream:
    print(trace.to_json(), file=stream)
```

Write one complete [`Trace.to_json()`](https://www.mlflow.org/docs/latest/api_reference/_modules/mlflow/entities/trace.html)
per line. A multi-call trace needs just one line. Use a distinct query ID
for each invocation, including retries. For a two-stage pipeline put the
candidate list in another successful `RETRIEVER` span in the same trace,
using the same query ID and cutoff.

| Input | Rule |
| --- | --- |
| Trace | Successful MLflow 3.18 SDK JSON with nonempty spans. The header, request ID attribute and binary trace ID must agree. Both `tr-<hex>` and `trace:/<location>/<hex>` IDs are supported. |
| Span | Exact `--retriever` name, successful status and ordered start and end times in nanoseconds. Other span names are ignored. |
| Inputs | Nonempty string `query_id` and signed 64-bit integer `cutoff` in the same unit as the query file. Recording time has no role in visibility. |
| Outputs | Ordered list of documents with nonempty string `id` and integer `metadata.revision` from 0 through 2⁶⁴−1. The archive benchmark uses 2⁶³−1 as its upper limit. |
| Coverage | Each trace must contain the requested roles. Every query must have exactly one call per selected role. An explicit `[]` is a valid empty retrieval. An absent call fails validation. |

Use `--candidates pool.jsonl` instead of `--candidate-span` for a separate
candidate log, or omit both if only final results are available. Include
[`--readiness`](diagnosis.md) to distinguish a pending embedding from a
search miss. Without evidence for a stage the report cannot attribute
losses to that stage.

The reader indexes just the selected IDs, cutoffs, durations and ordered
references in temporary SQLite tables. Disk use grows with the run. Memory
must still accommodate the largest individual trace and a replay batch.
Raw exports can contain private inputs, tags and document bodies.
Reports omit those fields but retain trace IDs, span IDs, document IDs
and **text supplied in the query file**. Review them before sharing.

For CI, use the usual [recall gates](retrieval.md#run-it-in-ci). An
invalid returned revision or failed gate exits 1 with evidence. Malformed
or incomplete input exits 2 before publishing a report. For a large run,
use `--jsonl` or just the summary. Full JSON and HTML collect every result.

## Investigate in Polars

Read the report from the first command. Missing measurements are null.
A recorded search returning nothing has zero hits. Keep the denominator
when aggregating so a query with one eligible target does not count as
much as one with five.

```python
import json
from pathlib import Path
import polars as pl
from revision_index.polars import replay_frame

report = json.loads(Path("traces.json").read_bytes())
calls = replay_frame(report["queries"])
print(calls.select("query_id", "trace_id", "pending_hits", "missed_hits", "dropped_hits"))
print(
    calls.group_by("snapshot")
    .agg(
        pl.col("observed_overlap").sum().alias("recovered"),
        pl.col("as_of_hits").sum().alias("published"),
        pl.col("observed_future").sum().alias("future"),
    )
    .sort("snapshot")
)
```

For a new replay, pass the iterator directly. Consume it inside the
context so replay can check for extra query IDs at the end. This example
loads just the observed calls, so the stage diagnostics stay null.

```python
from revision_index.mlflow import open_run
from revision_index.replay import Query, iter_replay
from revision_index.retrieval import Document, VectorIndex

d = Path("examples/retrieval")
docs = (Document(**json.loads(s)) for s in (d / "documents.jsonl").read_bytes().splitlines())
queries = (Query(**json.loads(s)) for s in (d / "queries.jsonl").read_bytes().splitlines())
index = VectorIndex(docs, dimension=2)
with open_run(d / "traces.jsonl", retriever="retrieve") as run:
    calls = replay_frame(iter_replay(index, queries, k=2, observed=run.observed))
```

The frame keeps integer ticks and nanoseconds and omits prompts and vectors.
Use `observed_overlap / as_of_hits` for published recall and
`searchable_overlap / searchable_hits` for searchable recall. A zero
denominator means recall is undefined.

## Check a real Faiss replay

[Explore the 210 archived calls](https://kenchengkc.github.io/mlflow-trace-archive-bench/retrieval/).
Select **1.7.2** and expand **MLflow trace** under a question to see
the archived span. Switch to **Searchable** to see which replacements
were available.

The [saved study](../examples/sklearn_history/FAISS.md) contains 30 prompts
at seven scikit-learn releases. We logged the 210 recorded rankings with
MLflow, archived them from PostgreSQL and read them back. The benchmark
uses fixture trace clocks. It preserves the real question cutoffs and
returned document versions.

```sh
python -m examples.sklearn_history.alignment
```

| Assign a ranked list to each question | Returned | ID only | ID and revision | From the future |
| --- | ---: | ---: | ---: | ---: |
| Match query ID | 1,050 | 1,015 | 1,015 | 0 |
| Reuse earliest by prompt | 1,050 | 821 | 511 | 0 |
| Reuse latest by prompt | 1,050 | 750 | 581 | 313 |

The last two rows simulate joining logs by question text. In the last
row ID-only scoring credits 169 wrong revisions. The 313 future hits
include documents outside the historical top five as well. These are
different counts. The first row uses each query's original ranked list.

To verify a real archive round trip, put the
[benchmark checkout](https://github.com/kenchengkc/mlflow-trace-archive-bench/tree/main/results/retrieval)
beside this repository. Use its saved export or generate a fresh one
with its PostgreSQL instructions.

```sh
gzip -dc ../mlflow-trace-archive-bench/results/retrieval/archived.jsonl.gz > archived.jsonl
python -m examples.sklearn_history.alignment --mlflow archived.jsonl \
  --retriever retrieve --html archived.html
```

The command requires every cutoff and ranked list to match before
attaching the trace IDs to the saved report. It reuses the previously
computed exact rankings. No inference or live tracking service is needed.
See also the [analytical replay benchmark](../benchmarks/trace.md).

## What if only some traces survived?

Strict replay rejects missing calls. The [coverage study](../examples/sklearn_history/coverage.py)
asks a separate question for this panel. Given its complete query roster
and published target lists, what could the full score be?

```sh
python -m examples.sklearn_history.coverage
python -m examples.sklearn_history.coverage --mlflow archived.jsonl --retriever retrieve
```

The first command deliberately hides the 19 questions with a miss in
release 1.7.2. The remaining 11 look perfect at **55/55**. Across the
whole release we can only establish **55/150 to 150/150**. The actual
score was 115/150. This is a stress test of selective loss, with no claim
that storage failures follow this pattern.

The second command scores only the supplied calls, even when given a subset.
The lower bound gives missing calls zero credit. The upper bound gives
each missing call all of its published targets, without assuming anything
about embedding readiness or the cause of loss. An observed empty result
contributes zero to both bounds. The study never fills missing calls from
the saved rankings.
