# Audit a retrieval pipeline

Provide a history of document revisions, dated queries and embeddings
in one vector space. Add a recorded run to check an external retriever.
If you also logged [candidate lists or embedding readiness](diagnosis.md),
you can see where hits were lost.

Use local JSON Lines or [Parquet files](parquet.md). The engine runs
offline. The optional [MiniLM example](../examples/sklearn_history/README.md)
shows how to generate embeddings.

## Try the smallest complete run

From a checkout, with Python 3.11+ and Rust 1.89+ in the build environment,
install into a virtual environment and run the fixture.

```sh
python -m pip install .
d=examples/retrieval
revision-replay "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --run "$d/run.jsonl" --min-recall 1 --html demo.html --out demo.json
```

Open `demo.html` locally. The supplied run gets all six exact hits. Select **Latest** and look at `q1`. Both results arrived too late. Switch to
**Post-filter** and the list is empty. **As of query time** still has the
original guide and note. In `q2` both latest hits are valid at the cutoff,
yet one has displaced a better result. Checking timestamps on returned
rows alone misses this error.

## Choose a replay mode

| Need | Command options |
| --- | --- |
| Interactive inspection of a small run | `--html FILE` and optionally `--out FILE` |
| Rank delayed embeddings by recoverable hits | [`--readiness FILE --backfill FILE`](diagnosis.md) |
| Summary counts only | Omit all output paths |
| One result per query with bounded buffering | `--jsonl FILE --batch-size 128` |
| Check quality separately for each release | [`--by-time FILE` and `--min-bucket-recall`](#diagnose-a-single-bad-release) |
| Corpus larger than RAM | Build a [disk archive](archive.md) and use `--archive` |
| Check the full archive before replay | `--archive --verify` |
| Read [Parquet](parquet.md) questions and any unarchived documents | `--parquet` |

Summary and JSON Lines modes consume batches in order and store query IDs
and recorded hits on disk. Pick one output mode per run. You can write full JSON and HTML together.

## Input contract

Use UTF-8 JSON Lines, one object per line. Blank lines are ignored. Repeated
object keys and unexpected fields are rejected. Timestamps are signed 64-bit
integer ticks. Use one clock and unit for the entire run. `--unix-seconds`
adds date labels to the viewer and leaves the comparisons unchanged.

### Documents

```jsonl
{"id":"guide","revision":1,"available_at":1,"vector":[0.8,0.6]}
{"id":"guide","revision":2,"available_at":4,"vector":[1,0]}
{"id":"guide","revision":3,"available_at":6,"vector":null}
```

- `id` is a stable nonempty document or chunk identifier. Split documents
  into chunks upstream. Keep chunk IDs stable or explicitly delete old chunks.
- `revision` is an unsigned 64-bit integer, unique within that ID. Higher
  numbers take precedence even when rows are unsorted or arrive out of order.
- `available_at` is the first tick when the reference corpus should include
  the revision. A null time excludes it from all rankings. To separate
  publication from indexing delay, use the publication tick here and
  supply a [readiness log](diagnosis.md).
- `vector` must be a nonempty finite array of the common dimension or null
  for a deletion. A deletion suppresses earlier revisions through the next
  higher visible live revision. A zero vector is a valid live row.
- Reuse the same encoder, preprocessing and similarity function. Normalize
  both document and query vectors for cosine ranking. For query and passage
  encoders with different prompts, keep those roles consistent across time.

### Queries

```jsonl
{"id":"q1","cutoff":3,"vector":[1,0],"text":"Which guide was current?","relevant":["guide"]}
```

The first three fields are required. Supply a unique ID for each query
instance. The cutoff is inclusive. Optional `text` and `snapshot` strings
label the report. `relevant` lists distinct document IDs, with any visible
one counting as a target. It never affects ranking. Use `--versions` with a
JSON object such as `{"1":"v1.0","2":"v1.1"}` only when revision numbers
share a consistent labeling scheme across your corpus.

### Recorded results

```jsonl
{"id":"q1","hits":[{"id":"guide","revision":1}]}
```

Pass `--run` to evaluate an external retriever. Log exact revision IDs at
retrieval time. Looking up a version later can silently attach the wrong
one. Supply one row for **every** query, in any order. An empty list means
that the retriever returned nothing. Return at most k hits without
duplicate ID/revision pairs. A run can include multiple versions of one ID,
but at most one can be visible. See the [working Faiss
adapter](../examples/sklearn_history/FAISS.md).

For [MLflow trace exports](mlflow.md), use `--mlflow traces.jsonl --retriever retrieve`
in place of `--run`. The span inputs must identify each query and its original
cutoff. Use `--candidate-span search` to read the matching candidate pools.

## Run it in CI

The command writes counts as JSON to stdout. `--out` writes the full JSON
report and `--html` creates the interactive viewer. Choose new paths on a
filesystem that supports hard links. Each file appears only after writing
finishes. Two files publish separately.
A report contains query text, identifiers, clocks and scores. It omits
embedding vectors. Omit `text` for sensitive prompts and treat exported
reports as sensitive when IDs or labels contain private information.

| Exit | Meaning |
| --- | --- |
| 0 | Replay succeeded and all requested gates passed |
| 1 | A recorded hit was invalid or a recall threshold failed |
| 2 | Input, options or output paths were invalid, or a requested recall gate had no expected hits |

All recall gates require `--run` or `--mlflow`. Invalid hits always fail, including
unverifiable hits. Set one or more thresholds in [0, 1].

| Flag | Fraction checked |
| --- | --- |
| `--min-recall` | `observed_overlap / as_of_hits` across all queries |
| `--min-searchable-recall` | `searchable_overlap / searchable_hits` across all queries, requires [`--readiness`](diagnosis.md) |
| `--min-bucket-recall` | Published recall in each occupied time bucket |

Equality passes. Each check uses the exact fraction and the decimal
threshold supplied on the command line. A zero denominator is an error.
For approximate indexes, calibrate the threshold on clean data with the
same scoring function. Set recall ignores differences in rank order.

## Diagnose a single bad release

A healthy overall score can hide a failed ingestion batch. The
[Faiss example](../examples/sklearn_history/FAISS.md#a-delayed-embedding-batch)
demonstrates this with a delayed release. Use
`--by-time` to write one JSON object per occupied cutoff, in ascending
time order. Unlike the per-query report, this file omits prompts and
document IDs. Each row includes the following fields.

| Field | Meaning |
| --- | --- |
| `first`, `last` | Inclusive time bounds as decimal strings |
| `counts` | The usual summary counts restricted to this interval |
| `latest_status` | Hit counts for visible, future, deleted, superseded and unknown evidence |
| `observed_status` | The same breakdown for a supplied run, omitted otherwise |

By default two questions share a bucket only when their cutoffs are
equal. Use `--bucket-ticks N` to group N ticks at a time starting at
multiples of N. For Unix seconds, 86,400 gives UTC days. Tick −1 belongs
to the interval ending at −1. Extreme buckets are clipped to signed
64-bit bounds. Empty intervals are omitted.

```sh
d=examples/retrieval
revision-replay "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --run "$d/run.jsonl" --by-time periods.jsonl --min-bucket-recall 0.95
```

Overall counts still go to stdout. For each interval, recall equals
`observed_overlap / as_of_hits`. A bucket below the threshold fails
the run with exit 1 and preserves the diagnostics. If any occupied
interval has no expected hits, the threshold is undefined. In that case
the command exits 2 without creating a file. Omit the threshold to
inspect such buckets. Invalid hits always fail the run. Choose the
threshold and interval size with the number of expected hits in mind.
A single miss can dominate an interval with few questions.

In Python, pass a stream of results to
`revision_index.buckets.summarize_by_time(rows, bucket_ticks=86400)`.
This consumes the input before yielding. It caches up to 256 summaries
and uses a SQLite temporary table to combine interleaved time periods.

## Reading the counts

The reference searches the highest visible revision of each ID before
taking the best k documents. **Latest** searches the corpus at the largest
representable cutoff. **Post-filter** drops unavailable hits from that
list without backfilling. **Observed** shows the supplied run.

| Count | Denominator and interpretation |
| --- | --- |
| `latest_invalid` | Divide by `latest_hits` for the fraction of final-snapshot hits unavailable at their historical cutoffs |
| `latest_queries_with_invalid_hits` | Queries with at least one unavailable hit in the final-snapshot ranking |
| `latest_changed_rankings` | Queries whose ordered ID/revision lists differ, including valid hits that displaced a historical winner |
| `latest_id_overlap` | Matches ignoring versions, with `as_of_hits` as denominator |
| `filtered_hits` | Number of latest hits retained, irrespective of historical rank |
| `filtered_overlap`, `observed_overlap` | Exact (ID, revision) set intersections per query, summed and divided by `as_of_hits` for micro recall |
| `observed_invalid` | Unavailable or unverifiable hits out of `observed_hits`. Includes `observed_unknown` |
| `as_of_target_hits`, `filtered_target_hits`, `observed_target_hits` | Count each query once if a visible target is retrieved. Divide by `eligible_queries`, the number with at least one live target |

A zero denominator leaves a rate undefined. The report stores raw counts.
Revision numbers and ticks in report records are decimal strings to preserve
precision in JavaScript. Trace status checks run in this order.

1. **unknown** for absent identity or unavailable timestamp.
2. **future** for a release beyond the cutoff.
3. **deleted** for a claimed tombstone or an ID currently deleted.
4. **superseded** for a version replaced by a different live revision.
5. **visible** for the active row. It may still be outside the best k.

## Python API

```python
from revision_index.replay import Query, Reference, replay, summarize
from revision_index.retrieval import Document, VectorIndex

index = VectorIndex(
    [
        Document("guide", 1, 1, [0.8, 0.6]),
        Document("guide", 2, 4, [1.0, 0.0]),
    ],
    dimension=2,
)

hit = index.search([1.0, 0.0], cutoff=3, k=1)[0]
assert (hit.id, hit.revision, hit.row) == ("guide", 1, 0)
report = replay(index, [Query("q", 3, [1.0, 0.0])], observed={"q": [Reference("guide", 2)]})
assert summarize(report)["observed_invalid"] == 1
```

`search_many(vectors, cutoffs, k=5)` preserves query order. The Python
wrapper accepts iterables and one-dimensional NumPy arrays, copying native
float32 buffers before releasing the GIL. It retains metadata for every
input row. During construction, allow room for the source, packed buffers,
decoded float32 rows and the final matrix. For large corpora, build a [DiskIndex](archive.md).
The `iter_replay` and `summarize_results` functions accept streamed
inputs. The convenience functions `replay` and `summarize` operate on
a complete report.

Each visible document costs one exact dot product. This makes the engine
useful as a reference for evaluating another retriever. Evaluate each permission scope separately. A replay cannot establish
training cutoffs or answer quality. See [design and
complexity](retrieval-design.md) and [CPU measurements](../benchmarks/retrieval.md).
