# Where did recall drop?

A document can be published before its embedding is searchable. Even a
perfect vector search will miss that version. Compare publication times,
embedding readiness and the actual results for the same queries.

## Try three failures

```sh
d=examples/retrieval
revision-replay "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --readiness "$d/ready.jsonl" --candidates "$d/candidates.jsonl" \
  --run "$d/served.jsonl" --html diagnosis.html
```

Open `diagnosis.html`. The run recovers three of six published hits and
three of five searchable hits.

| Query | Missing revision | Evidence |
| --- | --- | --- |
| q1 | note 1 | The candidate list contained the note. Final selection dropped it. |
| q2 | faq 1 | The vector was ready. Candidate search missed it. |
| q3 | guide 2 | The edit was published at tick 4. The query ran at 6 and the vector arrived at 7. |

## Log the stages

If you record both stages in MLflow, [replay the two spans](mlflow.md)
from one trace export. The same counts and gates apply.

Use the [usual document and query files](retrieval.md#input-contract).
For this audit, `available_at` means publication. Resolve edits and
deletions immediately. A pending edit hides the previous vector. This
model assumes current metadata and a single transition to searchable.

**Readiness** requires one row per non-null vector with a known publication
time, even if that revision never won. Use the same ticks as the queries.

```jsonl
{"id":"guide","revision":1,"ready_at":1}
{"id":"guide","revision":2,"ready_at":7}
```

A vector becomes searchable at `ready_at`, inclusive. Use `null` if it
stayed pending throughout the replay. A missing row is an error.
A write acknowledgement alone may be insufficient. For example,
[Weaviate queues asynchronous index updates](https://docs.weaviate.io/weaviate/concepts/vector-index#asynchronous-indexing).

**Candidates** use the [run format](retrieval.md#recorded-results) before
final selection. Supply one list per query, in any order. The list can
exceed k. Every served ID and revision must appear in that query's pool.
The CLI rejects a current hit logged before its vector was ready.

| Input | What you learn |
| --- | --- |
| `--run` | Exact historical hits recovered and invalid versions served |
| Add `--readiness` | Recall against the vectors that were actually searchable |
| Add `--candidates` | Which misses occurred before and after candidate generation |
| `--readiness` alone | Both exact rankings and the ceiling on published recall |

## Read the two rankings

`as_of` ranks current documents by score. `searchable` ranks the subset
whose vectors were ready at the cutoff. If the best document is pending,
the next one moves up. A document outside the published top k can take
the last slot.

| Count | What it includes |
| --- | --- |
| `ready_hits` | Ready members of the published top k |
| `searchable_hits` | The searchable top k, including replacements |
| `searchable_overlap` | Members of that list in the recorded run |
| `searchable_candidate_overlap` | Members of that list in the candidate pool |

Divide each overlap by `searchable_hits`. Counts sum across queries.
A query with no searchable documents contributes zero to both totals.
Matches require the same ID and revision, irrespective of order.

For each query, the exact top k splits into four counts when all logs
are present. `pending_hits` were unavailable. `missed_hits` were ready
but absent from the pool. `dropped_hits` reached the pool and disappeared
before serving. `observed_overlap` reached the user. Invalid candidates
count separately from invalid served hits. Only the latter fail the run.

Without candidates, `missed_hits` combines search and selection losses.
Without readiness, a candidate miss leaves indexing delay unresolved.
A reranker can improve relevance while reducing exact overlap.

In Python, pass the schedule to [replay](retrieval.md#python-api).

```python
from revision_index.replay import Query, Readiness, replay
from revision_index.retrieval import Document, VectorIndex

docs = [Document("guide", 2, 4, [2]), Document("note", 1, 2, [1])]
ready = [Readiness("guide", 2, 7), Readiness("note", 1, 2)]
index = VectorIndex(docs, dimension=1)
report = replay(index, [Query("q3", 6, [1])], k=1, readiness=ready)
row = report["queries"][0]
assert row["as_of"][0]["outcome"] == "pending"
assert row["searchable"][0]["id"] == "note"
assert report["backfill"][0]["gain"] == 1
```

## Choose a backfill budget

```sh
revision-replay "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --readiness "$d/ready.jsonl" --backfill plan.jsonl
```

Each line identifies a revision. `gain` counts pending appearances in
the exact top k. `ceiling_hits` is the number of recoverable hits if
this revision and all preceding ones had been ready at publication.
Divide by `as_of_hits` for the recall ceiling. Full reports include the
same plan. Use `--backfill` to stream it without storing a full report.

Removing other documents cannot push an exact top-k hit below k.
Each pending hit belongs to one revision, so the gains add. Sorting by
decreasing gain maximizes total overlap at every budget if each repair
costs the same. Ties use document ID, then numeric revision.

This is an upper bound for these queries under exact search. It does
not predict new traffic, unequal repair costs or answer quality.
[Compare held-out questions and Faiss search settings](../examples/sklearn_history/FAISS.md#what-to-fix-first).
See [how much an embedding cache recovered on VersionQA](../examples/versionqa.md).
