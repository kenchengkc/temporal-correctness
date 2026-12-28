# Exact retrieval under a memory limit

[This benchmark](disk.py) measures the process memory and elapsed time
required to build and query the same revision history in memory and on
disk. An independent NumPy scan checks the ordered top ten at every
cutoff, including the original row position and score of each result.

## When the vectors exceed physical memory

[Full run](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/oversize.jsonl) at
[8ac8678](https://github.com/kenchengkc/temporal-correctness/commit/8ac8678d65a6cf2832e508d23baac31237ea4767).
The VM reported 9.73 GiB of physical RAM. The input included 11.08 GiB
of 384-dimensional embeddings over 8,388,608 revisions of 2,097,152 IDs.
The finished SQLite file occupied 12.12 GiB. Each process had a hard
256 MiB address-space limit. The driver generated rows in batches.
No process loaded a full input matrix.

| Phase | Elapsed | Peak process RSS |
| --- | ---: | ---: |
| Build including generation | 218.43 s | 65.2 MiB |
| First 64-question search | 49.41 s | 43.2 MiB |
| Next three 64-question searches | 41.18, 40.03, 39.71 s | Same process |
| Verify integrity, fingerprint and windows | 494.92 s | 44.6 MiB |

All 630 returned hits matched the independent reference. The first
question preceded every release and correctly returned nothing. The
second used an all-zero query, forcing all 1,935,833 live IDs to tie.
The oracle also matched the 1,930,144 live IDs at the middle cutoff.
The search worker opened the archive in 0.75 ms. Opening reads the
manifest. Full verification ran separately in a fresh process and
reconstructed 7,124,981 live windows plus deletion intervals. It was
the most expensive engine operation on this machine.

Use these numbers as an offline batch measurement. Search time is for
an entire 64-question sweep. Linux can use free
memory outside the process for filesystem caching. The VM also ran
other correctness checks during the experiment.

### How much does the batch size matter?

A [second full run](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/oversize-batches.jsonl) at
[fcf7e8d](https://github.com/kenchengkc/temporal-correctness/commit/fcf7e8dc969afe0c04750c020fb05291b3979c96)
used the same inputs, per-process limit and verification step. We changed
`--batches 64` to `--batches 16 64`. Both workers answered the same 64
questions and reproduced the original answer digest. The rebuilt archive
also had the same source fingerprint.

| Batch size | Scans | First search | Median of three repeats | Peak RSS |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 4 | 143.03 s | 113.00 s | 43.0 MiB |
| 64 | 1 | 37.59 s | 35.13 s | 43.3 MiB |

On this workload the medians differed by a factor of 3.22. Large offline
jobs can trade more query memory for fewer scans. This run measured
batch 16 first and left the filesystem cache intact between workers.
The numbers include storage and scheduling effects. They cannot predict
the gain from a given batch size on a different machine.

## Sparse cutoffs

If a batch asks about January and December, revisions visible only in
June cannot affect its results. The [archive reader](../docs/archive.md)
skips those vectors before passing rows from SQLite to Rust.

The [benchmark](windows.py) searches 1,048,576 revisions of 16,384 IDs.
Each ID has 64 releases and 384 coordinates per vector. Each batch asks
64 questions for the top ten hits, with dates spread across the history.
The control scans one interval from the earliest cutoff to the latest.

| Distinct dates | Control vectors | Selected vectors | Control median | New median |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1,048,576 | 32,768 | 3.153 s | 0.740 s |
| 8 | 1,048,576 | 131,072 | 3.231 s | 1.299 s |
| 64 | 1,048,576 | 1,048,576 | 4.168 s | 3.951 s |

Both paths returned identical IDs, revisions, row positions and scores.
Vector counts measure SQL result rows. The reader still scans window
metadata. At 64 dates both paths use the same SQL, so the timing
difference there reflects run-to-run variation.

We alternated the order of 11 repetitions after one warmup pair on a
shared Linux VM with a Xeon Platinum 8573C, CPython 3.12.16, SQLite
3.55.0 and NumPy 2.5.5. The filesystem cache stayed warm.

```sh
python -m benchmarks.windows --keys 16384 --repeats 11
```

## CPU measurements

[Raw samples and checksums](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/disk-results.jsonl) from
[783eb18](https://github.com/kenchengkc/temporal-correctness/commit/783eb1808d95dbdf46dbac5824b761fb9b9dab4a)
on a shared Linux x86-64 VM. The column headings give the number of
probes sharing a scan. All three search columns time **64 questions**
and show the median elapsed milliseconds of five repeats. Input
generation and construction are separate. The final row skips the
in-memory baseline.

| Shape | Input rows | In memory, ms | Disk ×16, ms | Disk ×64, ms | Build on disk, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 8,192 | 48.6 | 108.7 | 31.3 | 0.41 |
| Medium | 32,768 | 238.7 | 289.5 | 99.8 | 0.87 |
| Large | 131,072 | 809.1 | 1,752.9 | 554.5 | 3.65 |
| Skew | 131,072 | 464.6 | 1,399.4 | 407.2 | 5.88 |
| Archive | 1,048,576 | — | 14,245.5 | 5,331.4 | 45.99 |

| Shape | In memory peak, MiB | Disk build peak, MiB | Disk ×16 peak, MiB | Disk ×64 peak, MiB |
| --- | ---: | ---: | ---: | ---: |
| Small | 68.5 | 46.5 | 43.7 | 43.8 |
| Medium | 178.7 | 46.3 | 43.8 | 43.8 |
| Large | 619.8 | 51.9 | 43.7 | 43.8 |
| Skew | 624.1 | 51.4 | 43.7 | 43.9 |
| Archive | — | 65.9 | 43.8 | 44.0 |

The larger batch makes one pass instead of four, and the Rust scanner
can [score adjacent queries together](scan.md). The in-memory reader
uses a different algorithm and can skip most of a deep history on a
single probe. The timings compare complete paths, so they cannot isolate
the effect of storage alone. Concurrent verification workers, scheduler
load and OS file caching varied during this sweep. Every shape produced
the same ordered answer digest and three visibility counts as its
independent reference. No latency threshold is enforced in CI.

## Reproduce

Use a release build of the extension. From the repository root in a
virtual environment on Linux, run the small check first.

```sh
python -m pip install '.[bench]'
python -m benchmarks.disk smoke --repeats 1 --limit 256
```

The driver creates a temporary directory under the current working
directory and removes it after each workload. Pass `--directory PATH` to
choose an existing directory on a different filesystem. Use a local disk
with hard-link support and several GiB free for `archive`. Avoid a
RAM-backed temporary directory when evaluating disk capacity.

For the main sweep, use two batch sizes and five repeated searches.
The one-million-row case checks the disk reader against the independent
scan and skips the memory-intensive baseline. The driver writes JSON
Lines, starting with interpreter, package, machine and workload metadata.

```sh
mkdir -p target/benchmarks
python -m benchmarks.disk small medium large skew archive \
  --batches 16 64 --repeats 5 --limit 256 --directory .. > target/benchmarks/disk-results.jsonl
```

A separate, opt-in `oversize` case needs **at least 16 GiB free**
before it starts. It generates 11.08 GiB of raw vectors. The driver checks
free space during the run and stops the current child below 3.25 GiB.
This check cannot reserve disk space against other writers. SQLite receives
the same temporary directory for external sorts. Allow enough time for the
reference scan and for repeated full reads of the archive.

```sh
(
  ulimit -v 262144
  python -m benchmarks.disk oversize --batches 64 --repeats 3 \
    --verify --limit 256 --directory .. > target/benchmarks/oversize.jsonl
)
```

Here the Bash subshell also limits the driver and oracle to a 256 MiB
address space. The cap applies independently to each process.

### Workloads

| Name | Input rows | Distinct IDs | Revisions per ID | Raw vectors (MiB) |
| --- | ---: | ---: | --- | ---: |
| smoke | 256 | 64 | 4 | 0.35 |
| small | 8,192 | 2,048 | 4 | 11.08 |
| medium | 32,768 | 8,192 | 4 | 44.31 |
| large | 131,072 | 32,768 | 4 | 177.23 |
| skew | 131,072 | 16,385 | 65,536 for one ID, 4 elsewhere | 177.23 |
| archive | 1,048,576 | 262,144 | 4 | 1,417.85 |
| oversize | 8,388,608 | 2,097,152 | 4 | 11,342.77 |

Each vector contains 384 binary32 coordinates. Raw bytes count every
non-deletion row, including revisions with unknown release times. They
exclude IDs, timestamps, metadata, indexes and file format overhead.

A seeded NumPy PCG64 stream generates vectors in blocks of at most 1,024.
An affine permutation scatters each ID's history across the input without
storing a shuffle array. The multiplier is odd and the row count is a
power of two, so every logical slot occurs exactly once. The generator
includes simultaneous releases, out-of-order revisions, deletions and
restorations, and unknown availability.
The skewed workload puts half the archive under one ID, so an algorithm
buffering the full history of each ID would need to hold 65,536 rows.

A separate seed generates 64 queries. The first precedes every release,
the second is an all-zero query at the final cutoff to exercise lexical
tie-breaking, and the third probes the middle of the release range. The
other 61 cutoffs are sampled uniformly from that range. Both indexes
receive the same vectors and cutoffs, in the same order, at every batch
size.

### What the driver measures

- **Build** includes row and vector generation. The disk worker also
  finalizes the archive, opens the resulting reader and closes it. Both
  workers import NumPy and prepare query inputs before starting the timer.
- **Open** measures creating a new reader for the completed archive in a
  fresh process. Each disk batch size gets its own process. The in-memory
  worker builds and searches in one process because that index is
  transient.
- **Search** measures one call returning all 64 result lists. The driver
  reports the first call separately, followed by elapsed and process CPU
  times for repeated calls. A batch of 64 scans the archive once. A batch
  of 16 requires four scans for the same queries. Count lookups and answer
  validation are timed separately or excluded.
- **Peak memory** uses process high-water resident set size from
  `getrusage`. This includes the interpreter, imported libraries, input
  generator, index and transient buffers. File pages cached separately
  by the OS are outside the process figure. A new worker does not imply
  cold storage. The driver leaves the filesystem cache intact.
- **Verify** is optional. With `--verify` the driver opens the finished
  archive in another worker after the last search and checks integrity,
  source rows and every window. It also compares the fingerprint against
  the builder's. Timing includes opening the reader.
- **Limit** applies a hard Linux `RLIMIT_AS` in MiB to each disk worker
  before importing NumPy and the extension. The limit bounds process
  virtual address space, a different quantity from peak resident memory.
  Omit `--limit` on macOS. The driver skips the in-memory index for
  `archive` and `oversize`, checking the disk result against the bounded
  oracle directly.

### How equality is checked

The oracle consumes fixed-size blocks. For short histories, it checks
each candidate against every higher revision for that ID, including
tombstones. For the single long history it sweeps ascending revision
numbers and keeps one winning choice per cutoff. It computes products in
binary64 and takes the final ordered cumulative sum to match the exact
score definition. It sorts each block by decreasing score and increasing
ID and merges the best candidates. An item below tenth place in its own
block already has ten better candidates in the full archive.

Every timed result must match the first result. The driver compares its
SHA-256 digest against the oracle before printing the workload. The
digest covers the ordered lists, ID, revision, availability, source row
and hexadecimal binary64 score. It also checks the number of live IDs
at the first three cutoffs using independent calls to `count`.
