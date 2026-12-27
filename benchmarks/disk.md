# Exact retrieval under a memory limit

[This benchmark](disk.py) measures the process memory and elapsed time
required to build and query the same revision history in memory and on
disk. An independent NumPy scan checks the ordered top ten at every
cutoff, including the original row position and score of each result.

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
python -m benchmarks.disk small medium large skew archive \
  --batches 16 64 --repeats 5 --limit 256 --directory .. > disk-results.jsonl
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
    --limit 256 --directory .. > oversize.jsonl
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
