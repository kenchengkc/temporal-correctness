# Replay embeddings from Parquet

Use the optional `parquet` extra to read one local file at a time with
PyArrow and NumPy. Build a [disk archive](archive.md) once, then replay
different query files without loading the corpus into memory. The example
also uses Polars to write two small input files.

From the checkout, install with Python 3.11+ and Rust 1.89+.

```sh
python -m pip install '.[parquet,polars]'
```

## A deletion between two queries

The guide is the best match at tick 3. At tick 4 a deletion takes effect.
Filtering today's results for the earlier query would miss the guide.

```python
import polars as pl

pl.DataFrame(
    {
        "id": ["guide", "faq", "guide"],
        "revision": [1, 1, 2],
        "available_at": [1, 2, 4],
        "vector": pl.Series([[1, 0], [0, 1], None], dtype=pl.List(pl.Float32)),
        "language": ["en", "en", "en"],
    }
).write_parquet("docs.parquet")

pl.DataFrame(
    {
        "id": ["before", "after"],
        "cutoff": [3, 4],
        "vector": pl.Series([[1, 0], [1, 0]], dtype=pl.Array(pl.Float32, 2)),
        "relevant": [["guide"], ["faq"]],
    }
).write_parquet("queries.parquet")
```

Choose new paths for the archive and results.

```sh
revision-archive build docs.parquet docs.ri --dimension 2 --parquet
revision-replay docs.ri queries.parquet --archive --parquet -k 1 --jsonl results.jsonl
```

Both queries find their targets in `as_of`. Only the second finds its
target in `filtered`. The totals include `as_of_target_hits=2` and
`filtered_target_hits=1`. For a small corpus, run the same comparison in
memory with `revision-replay docs.parquet queries.parquet --parquet -k 1`.
Without `--archive`, `--parquet` applies to both inputs. A recorded
[retrieval run](retrieval.md#recorded-results) stays in JSON Lines.

## Column types

Columns may occur in any order. The readers reject duplicate column names
and request only the fields below. Declare a concrete type even when
every value is null or every list is empty.

| Input | Column | Required type and meaning |
| --- | --- | --- |
| Both | `id` | Nonempty UTF-8 string. Query IDs must be unique. |
| Both | `vector` | List of floating-point coordinates. A null document list deletes the ID. A query always needs a vector. |
| Documents | `revision` | Integer in [0, 2⁶⁴ − 1]. Each (ID, revision) pair must be unique. |
| Documents | `available_at` | Integer tick or null for unknown availability. Unknown revisions never win. |
| Queries | `cutoff` | Inclusive integer tick in the same units as `available_at`. |
| Queries | `text`, `snapshot` | Optional UTF-8 strings. Omitted columns default to empty strings. |
| Queries | `relevant` | Optional list of unique, nonempty UTF-8 document IDs. Defaults to an empty sequence. |

Ticks must fit signed 64-bit integers. Convert timestamps to a shared
integer unit before writing. Boolean and floating-point columns cannot
represent ticks or revisions here. A supplied optional query field
cannot be null.

Variable, large and fixed-size lists are accepted. Each live vector must
have the same positive width as the index, including versions with unknown
availability. Coordinates must be non-null and finite after conversion
from float16, float32 or float64 to float32. For nullable vectors,
`pl.List(pl.Float32)` works across more Parquet writers. Some older
PyArrow versions misread null fixed-size lists as empty lists. The reader
can relax the fixed-size annotation when the physical schema matches,
then checks the original width itself. If decoding fails, use variable
lists or upgrade PyArrow.

## Python streaming

```python
from revision_index.disk import DiskIndex
from revision_index.parquet import documents, queries
from revision_index.replay import iter_replay

rows = documents("docs.parquet", batch_size=512)
with DiskIndex.build("second.ri", rows, dimension=2) as index:
    prompts = queries("queries.parquet", batch_size=256)
    for row in iter_replay(index, prompts, k=1, batch_size=64):
        print(row["id"], row["as_of"][0]["id"])
```

The readers use single-threaded Arrow batches of up to 1,024 rows by
default. Batch size limits row count. Decoding also needs file metadata,
compressed pages and buffers whose sizes depend on the writer and data.
Float32 vectors are read-only NumPy views. Retaining one can keep its
batch buffer alive. Pass the iterators directly to consumers and exhaust
them to check every row. Errors can occur after a valid prefix.
The separate `iter_replay` batch size (`--batch-size` on the CLI)
controls how many questions share a scan of the archive.

## Reproduce the delayed-release audit with Polars

Start with the [generated scikit-learn inputs](../examples/sklearn_history/README.md#reproduce-the-experiment).
The following conversion uses variable-length document vectors for
deletions and fixed-size query vectors for a 384-coordinate encoder.
It materializes the small example in Polars. For larger inputs, write
each Parquet file directly from your embedding job.

```python
from pathlib import Path
import polars as pl

data = Path("sklearn-run")
for stem in ("documents", "queries"):
    frame = pl.read_ndjson(data / f"{stem}.jsonl")
    dtype = pl.List(pl.Float32) if stem == "documents" else pl.Array(pl.Float32, 384)
    frame.with_columns(pl.col("vector").cast(dtype)).write_parquet(
        data / f"{stem}.parquet", row_group_size=37
    )
```

The published [Faiss trace](../examples/sklearn_history/delayed.jsonl)
deliberately withholds embeddings for the last release. Its overall
recall passes 95%. Running the per-release check below exits 1 and
writes all seven intervals.

```sh
d=sklearn-run
revision-archive build "$d/documents.parquet" "$d/columnar.ri" --dimension 384 --parquet
revision-replay "$d/columnar.ri" "$d/queries.parquet" --archive --verify --parquet \
  -k 5 --run examples/sklearn_history/delayed.jsonl --by-time "$d/buckets.jsonl" \
  --batch-size 17 --min-bucket-recall 0.95
```

On the pinned CPU example, JSON Lines and Parquet yielded the same
[archive fingerprint](../examples/sklearn_history/FAISS.md#a-delayed-embedding-batch).
Using 37-row Parquet groups and 17-question replay batches reproduced
the [recorded intervals](../examples/sklearn_history/periods.jsonl)
byte for byte. Compare with `cmp sklearn-run/buckets.jsonl examples/sklearn_history/periods.jsonl`.
