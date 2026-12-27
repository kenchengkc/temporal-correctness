# Auditing a long retrieval trace

[This benchmark](trace.py) scales the number of questions and recorded
hits while keeping the corpus fixed. It runs the installed CLI in a fresh
process. An analytic reference checks all 17 summary counters and the
exit code. The optional row check also validates each ordered result,
including release time, evidence status, exact score and target identity.

## One million questions

The [measured run](trace-million.json) used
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

A [repeat after the time-bucket changes](trace-repeat.json) at
[8ac8678](https://github.com/kenchengkc/temporal-correctness/commit/8ac8678d65a6cf2832e508d23baac31237ea4767)
again matched every row, with identical counters and byte lengths. The CLI
took 580.80 seconds with 24.3 MiB peak RSS. Both measurements used the
same workload and shared VM. Differences in elapsed time alone do not
establish a change in performance.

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
python -m benchmarks.trace --queries 1000000 --batch-size 128 --limit 128 \
  --check-rows --directory .. > trace-million.json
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
