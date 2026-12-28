# Replay a corpus that exceeds memory

Use `DiskIndex` to evaluate offline retrieval runs against the same
changing corpus. Build once from unsorted revisions. Each evaluation
scans visibility windows and skips vectors between the requested
cutoffs. Storage is a local SQLite file. The
standard install includes the Rust scanner and needs only Python's
standard library at runtime.

For short, interactive searches that fit in memory, use
[VectorIndex](retrieval.md#python-api). Opening an archive is cheap, but
a single random question can still require a scan of the entire corpus.

## Build and audit

From the checkout, install in a fresh virtual environment with Python
3.11+ and Rust 1.89+. The sample needs no external data.

```sh
python -m pip install .
d=examples/retrieval
revision-archive build "$d/documents.jsonl" demo.ri --dimension 2
revision-archive info demo.ri
revision-archive verify demo.ri
revision-replay demo.ri "$d/queries.jsonl" --archive -k 2 \
  --run "$d/run.jsonl" --min-recall 1 --batch-size 2 --jsonl results.jsonl
```

The archive has five source rows and four live windows. The supplied
run recovers six historical hits. Each output line contains one
query's `latest`, `filtered`, `as_of` and, when supplied, `observed`
results. The final counts go to stdout. The [input format and exit
codes](retrieval.md) also apply to archives. If your embeddings are
already in columnar storage, see [Parquet input](parquet.md).

- For bounded process memory, request only counts or use `--jsonl`.
  `--html` and `--out` collect the entire report, including query text.
- A batch of 128 questions can require 256 searches, one historical
  and one latest per question. Identical (cutoff, packed vector) probes
  share a result within a batch. Increasing `--batch-size` reduces the
  number of scans at the cost of larger buffers and more heaps.
- Query IDs must be unique across the run. The CLI stores a temporary
  query ledger and a separate lookup table for `--run`. The trace
  may be in any order. Its lines always use JSON, even with `--parquet`.
  Allow local temporary space proportional to the IDs and trace.
- Supply new output paths. An invalid final query, missing trace row
  or malformed input discards the staged JSON Lines file. A valid run
  that fails a quality gate still writes a report and exits with code 1
  so the failures can be inspected.

## Python

```python
from revision_index.disk import DiskIndex
from revision_index.replay import Query, iter_replay, summarize_results
from revision_index.retrieval import Document

docs = [
    Document("note", 2, 7, None),  # deleted at tick 7
    Document("note", 1, 3, [1, 0]),
    Document("guide", 1, 4, [0, 1]),
]
with DiskIndex.build("example.ri", iter(docs), dimension=2) as index:
    print(index.fingerprint)
    assert index.count(7) == 1

with DiskIndex("example.ri") as index:
    hits = index.iter_search([[1, 0], [1, 0]], [6, 7], k=1)
    assert [(h.id, h.row) for [h] in hits] == [("note", 1), ("guide", 2)]
    questions = (Query(f"q{t}", t, [1, 0]) for t in range(3, 10))
    rows = iter_replay(index, questions, k=1, batch_size=4)
    assert summarize_results(rows)["queries"] == 7
```

Exhaust result iterators to check all inputs. An error in a later batch
can follow previously yielded results. `search_many` and `replay` collect
all returned rows. The caller owns any observed mapping passed to the
Python API. Use the CLI's `--run` for disk-backed trace storage.

## Archive lifecycle

One build consumes the document iterator once. Set `dimension` to the
embedding width even for an empty corpus. All input vectors are checked
for width and finiteness, including rows that never win. Positions are
zero-based offsets in source order. The file retains all embeddings,
including deleted history and versions with unknown availability. Apply
the same access and retention policy as for the source data.

Builds stage a private database in the destination directory, close the
transaction, then create a hard link at the final path. Concurrent writers
cannot replace an existing file. Use a filesystem that supports local
hard links. Allow disk space for all vectors, metadata, indexes and
temporary sorts. Abrupt termination may leave a staging directory.
Publication provides atomic visibility, without a guarantee of durability
across a power loss.

Open a separate reader per thread. Treat the file as immutable for the
entire lifetime of every reader. Build a new path when the corpus changes.
The reader uses SQLite's read-only immutable mode, which assumes the file
cannot change. Never update or truncate the database underneath a reader.

Opening checks the application ID, format version and manifest. To check
the full file use `verify()`, `revision-replay --archive --verify` or
`revision-archive verify FILE --expect DIGEST`. Verification checks SQLite
integrity, reconstructs the source fingerprint and recomputes every
visibility window. It can require a full external sort.

The SHA-256 fingerprint identifies the ordered normalized inputs, including
the dimension, stable ID, revision, availability, deletion flag and
little-endian binary32 vectors. Reordering rows changes the fingerprint
and source positions even if the rankings stay identical. Save a trusted
fingerprint with the experiment. An embedded checksum alone cannot
authenticate a file. Open archives only from trusted sources.

## Why a scan is exact

1. Sort metadata by ID and descending unsigned revision. The disk format
   subtracts 2⁶³ from revisions to preserve their order in signed SQLite
   integers. Reject adjacent duplicate identities before considering
   visibility.
2. For each ID, maintain the earliest known release among higher revisions.
   A row at tick `a` wins from `a` until just before that release. Skip
   unknown timestamps and empty intervals. The first known winner extends
   through the maximum tick. A minimum-tick release prevents any
   subtraction below that tick. Tombstones close earlier windows and
   remain available for evidence checks.
3. Group adjacent cutoff ticks. SQLite skips windows between groups
   before fetching vectors. If there are more than 128 groups, bridge
   the smallest gaps to keep SQL statements bounded. The Rust scanner
   checks every cutoff against each remaining window with two binary
   searches, so bridging gaps only adds work. The scanner packs eight
   adjacent queries together and adds products in coordinate order using binary64. Each
   query maintains its own heap ordered by score and lexical ID rank.
   After each block that heap contains the best k visible rows so far.
   Disjoint windows guarantee at most one candidate per ID.
4. Resolve the retained row positions back to original identities and
   return lists in input query order. Compare against the
   [independent enumeration](../checks/exhaustive_disk.py) or run the
   [bounded NumPy reference](../benchmarks/disk.md).

For `B` distinct probes, `D` coordinates and depth `k`, scanner storage
is O(BD + Bk) plus a block of vectors. The reader targets 1 MiB of vector
bytes per fetch, with at least one row and at most 4,096 rows. Allow for
decoder copies, SQLite caches, input batches, variable-length IDs and
any retained results. The largest individual record must fit in memory.
A scan visits window metadata, fetches the selected vectors and performs
one D-coordinate dot product per visible (probe, document) pair.
[Compare sparse and dense batches](../benchmarks/disk.md#sparse-cutoffs). Exact
ranking can be expensive when most documents are live at most cutoffs.
