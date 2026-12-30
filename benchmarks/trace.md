# Auditing a long retrieval trace

[This benchmark](trace.py) scales the number of questions and recorded
hits while keeping the corpus fixed. It runs the installed CLI in a fresh
process. An analytic reference checks all 17 summary counters and the
exit code. The optional row check also validates each ordered result,
including release time, evidence status, exact score and target identity.

## What does an MLflow export cost to replay?

[Revision e551852](https://github.com/kenchengkc/temporal-correctness/tree/e551852af88d44b11527702891b2159b07f6d461)
ran the same 100,000 historical queries against two formats. Both put
results in reverse query order. The [raw measurements](trace-mlflow.jsonl)
include four pairs, alternating which format went first. All 17 counters
matched in each pair.

| Summary only | Trace bytes | Median elapsed | Range | Highest peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Plain run | 5,640,000 | 18.11 s | 17.74–18.87 s | 36.0 MiB |
| MLflow | 85,950,000 | 19.18 s | 19.03–19.63 s | 36.3 MiB |

The trace alone was 15.2 times larger with MLflow. These are end-to-end
CLI timings, including vector search, input parsing and SQLite lookups.
They do not isolate the cost of the JSON decoder. The synthetic export
contains one span per trace with no passage text or unrelated spans.
Real trace sizes will vary.

### Check every result at one million queries

| MLflow input | Exact hits | Invalid hits | CLI exit | Elapsed | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 600,000 | 200,000 | 1 | 235.99 s | 37.1 MiB |
| Clean | 1,000,000 | 0 | 0 | 219.21 s | 37.7 MiB |

The mixed run contains 100,000 unknown, 50,000 future and 50,000 superseded
hits. The clean run returns the right ID and revision every time. Both runs
checked each row for the correct query, ranking, visibility, trace ID, span
ID and nanosecond duration. The CLI writes a JSONL report in these runs.
Input generation and the independent comparison happen outside the timer.

All measurements used a release build, CPython 3.11.5 and SQLite 3.42.0
on an Apple M5 running macOS 26.4, with batches of 128. Peak RSS is the
CLI process's maximum resident memory. The temporary SQLite files use
additional disk space. The corpus stays fixed at 1,536 rows by 384
dimensions. We did not set a memory limit. The two large runs are
correctness checks with one sample each.

```sh
python -m benchmarks.trace --queries 100000
python -m benchmarks.trace --queries 100000 --mlflow
python -m benchmarks.trace --queries 1000000 --mlflow --check-rows
python -m benchmarks.trace --queries 1000000 --mlflow --check-rows --clean
```

To inspect [replayed Faiss results](../docs/mlflow.md#check-a-real-faiss-replay)
instead, use the saved MLflow archive. Its retrieval rankings come from the
real seven-release study.

## One million questions

The [measured run](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/trace-million.json) used
[783eb18](https://github.com/kenchengkc/temporal-correctness/commit/783eb1808d95dbdf46dbac5824b761fb9b9dab4a)
on a shared Linux x86-64 VM with CPython 3.12.16. All 1,000,000 JSON
Lines results and all 17 counters agreed with the independent reference.
The CLI read 890,664,128 bytes, wrote 412,050,000 bytes and took 716.23
seconds with **24.7 MiB peak RSS** under a 128 MiB address-space limit.
Timing includes writing the output. Other CPU workers were active.

The audit correctly exited 1. Of the 900,000 reported hits, 200,000
were invalid and 100,000 were visible but wrong. Of the 1,000,000
expected hits, 600,000 were recovered. The benchmark exited 0 after
checking those results. It used the in-memory index on a deliberately
small 1,536-row corpus to isolate the effect of scaling the trace.

A [repeat after the time-bucket changes](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/trace-repeat.json) at
[8ac8678](https://github.com/kenchengkc/temporal-correctness/commit/8ac8678d65a6cf2832e508d23baac31237ea4767)
again matched every row, with identical counters and byte lengths. The CLI
took 580.80 seconds with 24.3 MiB peak RSS. Both measurements used the
same workload and shared VM. Differences in elapsed time alone do not
establish a change in performance.

The [clean control](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/trace-clean.json) used the wheel from
[5397ed0](https://github.com/kenchengkc/temporal-correctness/commit/5397ed06ece1f1510ff709270e4187520005e257)
on Python 3.11.18, with batches of 32 under the same address-space
limit. The CLI accepted all 1,000,000 observations and reported zero
invalid hits. The checker matched all 1,000,000 rows and all 17 counters.
The clean run changes the runtime, batch size and trace contents, so it
serves as a correctness control only.

## Reproduce

Use Python 3.11+ and a release build of the extension. The benchmark uses
only the standard library and the installed project. From a checkout in
a virtual environment, run both controls.

```sh
python -m pip install .
python -m benchmarks.trace --check-rows
python -m benchmarks.trace --check-rows --clean
```

The default 257 questions exercise two full batches of 128 and a final
batch of one. For the million-query run on Linux, allow at least 2 GiB of
scratch space on a local disk. Choose an existing directory with
`--directory`. Inputs, SQLite scratch tables and result rows live in a
temporary folder there. The driver removes the folder after checking the
results. Redirect stdout separately to keep measurements.

```sh
mkdir -p target/benchmarks
python -m benchmarks.trace --queries 1000000 --batch-size 128 --limit 128 \
  --check-rows --directory .. > target/benchmarks/trace-million.json
```

To check a fully correct retriever, use the same input size and ask
the generator for the exact revision on every question.

```sh
python -m benchmarks.trace --queries 1000000 --batch-size 32 --limit 128 \
  --check-rows --clean --directory .. > target/benchmarks/trace-clean.json
```

Omit `--check-rows` for a summary-only pass. Both modes read the full
question and trace files and enforce `--min-recall 1`. The benchmark exits
zero only when the recorded audit outcome matches the reference. The
mixed trace deliberately makes the CLI exit 1. With `--clean` the CLI
must exit 0.

## Why the answer is known exactly

There are 384 documents and four releases numbered 0 through 3, for
1,536 revisions. At release `r`, document `j` has a 384-dimensional one-hot
vector with its one at coordinate `(j + r) mod 384`. The active vectors
are therefore a permutation of the standard basis.

Question `i` uses basis coordinate `b = i mod 384` and cutoff
`t = (i + floor(i / 384)) mod 4`. All 128 query vectors in a full default
batch are distinct. For each cutoff there is one exact match with score
one. Its ID is `(b - t) mod 384`. Every other score is zero. The test
uses k = 1 and declares that ID as the only target. The final release
returns the same ID and revision exactly when `t = 3`.

The driver writes questions in ascending ID order and recorded results
in **reverse order**. Every question has a trace record, even when the
retriever returned nothing. In each 40-question period the first four
queries have empty hit lists, the next four cite revision 4, the next
four swap adjacent versions, and the next four cite a different visible
document. The last 24 cite the exact historical answer. Swapping the low
bit of the revision alternates between a future and a superseded release.

| Recorded result | Expected count at one million | Effect |
| --- | ---: | --- |
| Exact ID and revision | 600,000 | Visible and relevant |
| Different visible ID | 100,000 | Valid with no recall credit |
| Future revision | 50,000 | Invalid |
| Superseded revision | 50,000 | Invalid |
| Unknown revision | 100,000 | Invalid and unverifiable |
| No hit | 100,000 | No recall credit |

The count reference uses complete periods and the length of the final
partial period. It does not run a second retrieval implementation. For
one million questions it expects 900,000 recorded hits, including 200,000
invalid ones. Exactly 250,000 final-snapshot hits survive the historical
cutoff. The row checker consumes one line at a time and rejects missing,
extra or reordered rows.

## Measurement scope

`cli_ms` measures child startup, document indexing, JSONL parsing, trace
alignment, retrieval, summary aggregation, optional JSONL output and
process exit. Generating synthetic inputs and validating the answers are
outside that timer. `cli_peak_mib` is the child high-water resident set
size from `getrusage`. `--limit` sets the hard and soft Linux address-space
limits in MiB on the driver and is inherited by the CLI. The limit applies
to each process independently. Omit it on macOS.

The benchmark exercises input volume, identity alignment and streaming
output on synthetic vectors. For the separate cost of a growing document
archive, see [disk retrieval](disk.md). For retrieval over actual text,
see [the MiniLM experiment](../examples/sklearn_history/README.md).

## A single missed hit across 100,000 periods

The [columnar integration test](../tests/integration/test_columnar_replay.py)
checks whether one misplaced result survives global aggregation. This is
a separate synthetic workload from the reverse-ordered JSON Lines run
above. It builds an archive from Polars, verifies it, and replays
fixed-width Parquet questions against it. For the extended run, install
the `test` extra, then run the test with a fresh base path.

```sh
t=$(mktemp -d)
BUCKETS_PER_RELEASE=25000 python -m pytest -q tests/integration/test_columnar_replay.py -k published \
  --basetemp="$t/case"
```

Each release rotates the basis vectors by one position, so the winning
document is known analytically. Ten passes through the same 100,000
periods place 99,999 other periods between consecutive questions from
one period. Trace rows are in reverse order. The last question returns
a different live document. Both gates use a threshold of 0.95.

| Measurement at [fcf7e8d](https://github.com/kenchengkc/temporal-correctness/commit/fcf7e8dc969afe0c04750c020fb05291b3979c96) | Result |
| --- | ---: |
| Expected hits recovered | 999,999 / 1,000,000 |
| Invalid observed revisions | 0 |
| Occupied periods below 95% recall | 1 / 100,000 |
| Recall for ticks 499990 through 499999 | 9 / 10 |
| Exit with both gates | 1 |
| Exit with the global gate only | 0 |

The test checks every interval and expects the CLI to return 1.
To reproduce the [global-only control](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/columnar-control.json) after that
test, reuse the inputs and compare the two files.

```sh
d=$(dirname "$(find "$t/case" -name periods.jsonl -print -quit)")
revision-replay "$d/archive.ri" "$d/queries.parquet" --archive --verify \
  --parquet --run "$d/trace.jsonl" -k 1 --min-recall 0.95 \
  --by-time "$d/global-only.jsonl" --bucket-ticks 10
cmp "$d/periods.jsonl" "$d/global-only.jsonl"
```

Both reports contained 100,000 lines and matched byte for byte. Their
SHA-256 on Linux was
`b2f130a5c2a187f717d4bd54abf485381b850c16189138ab8fe2fa6165eb8c51`.
The data deliberately contain one error. This tests detection.
It gives no estimate of how often retrieval fails in production.

## A single wrong replacement

Run the same test with `-k searchable` in a fresh directory. The final
release withholds one vector. For each of the 652 queries that would
rank it first, a second document scores 0.5 and all others score zero.
The run returns that second document every time except the last.

Published overlap is 999,348 / 1,000,000. All 652 missing targets are
pending. Searchable overlap is 999,999 / 1,000,000. The test requires
`--min-searchable-recall 1` to catch the single error and checks its
location across all 100,000 periods.
