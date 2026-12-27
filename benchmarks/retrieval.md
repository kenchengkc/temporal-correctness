# How much does revision history cost an exact retriever?

This experiment varies history depth while holding query vectors, release
cutoffs and the set of live IDs fixed at each embedding width. Both Rust
methods score exactly the same visible vectors, once each. The question is
how to find and read those vectors.

With **384 coordinates and 64 revisions per document**, the
[interval tree](../docs/retrieval-design.md) took **107.829 ms** for 96
top-10 queries. A binary search per document took **239.772 ms**. The tree
also took 750.479 ms to build in that run, so the savings on one batch
would not repay its setup cost. With one revision per ID, the results
were mixed. At width 128 the tree was slightly slower.

## Results

Wall time in milliseconds for a batch of 96 queries on one CPU thread.
Search columns report medians of seven timed samples. Build is a single
separate measurement of `VectorIndex::build`. The ratio divides the
predecessor median by the tree median. The last column counts pairs where
the tree finished sooner.

| Width | Revisions per ID | Tree build | Predecessor | Tree | Ratio | Tree wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 2.276 | 24.042 | 24.945 | 0.96× | 3/7 |
| 128 | 8 | 41.929 | 39.162 | 31.643 | 1.24× | 7/7 |
| 128 | 64 | 186.641 | 116.623 | 36.618 | 3.18× | 7/7 |
| 384 | 1 | 3.525 | 72.881 | 64.761 | 1.13× | 5/7 |
| 384 | 8 | 29.255 | 138.377 | 105.842 | 1.31× | 5/7 |
| 384 | 64 | 750.479 | 239.772 | 107.829 | 2.22× | 7/7 |
| 768 | 1 | 1.507 | 173.778 | 162.476 | 1.07× | 3/7 |
| 768 | 8 | 175.432 | 225.928 | 187.495 | 1.20× | 6/7 |
| 768 | 64 | 487.008 | 227.438 | 136.676 | 1.66× | 6/7 |

At 64 revisions the baseline's vector blocks per ID occupy whole multiples
of 4 KiB. A separate run with 63 revisions changed that alignment. The tree
retained a lower median at all three widths. The control also changes the
exact version schedule and vectors, so it cannot isolate a specific cache
effect.

| Width | Revisions per ID | Tree build | Predecessor | Tree | Ratio | Tree wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 63 | 129.391 | 96.267 | 40.453 | 2.38× | 7/7 |
| 384 | 63 | 621.498 | 195.872 | 86.332 | 2.27× | 7/7 |
| 768 | 63 | 410.719 | 353.824 | 138.274 | 2.56× | 7/7 |

Inspect [all 84 timed pairs](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/retrieval.csv). This was a shared Linux
x86-64 VM with an AMD EPYC 9V74 virtual CPU, Rust 1.101.0 and release
settings from Cargo.toml. Some samples had substantial scheduling noise.
For example, the 128-wide single-revision tree ranged from 19.867 ms to
123.576 ms. We retained every timed sample. No hardware counters or
statistical significance tests were used.

## Experiment

- **Archive.** 2,048 synthetic IDs, seeded random binary32 coordinates in
  [−1, 1), one initial release every 1,024 ticks in shuffled ID order.
  Later revisions of each ID are evenly spaced from its first release to
  the archive horizon. Revision numbers increase with time. Every revision
  has a nonempty live window. Unit tests cover tombstones, delayed arrivals
  and missing availability separately.
- **Requests.** 96 distinct cutoffs in shuffled order, spanning the second
  half of the archive. Each introduces at least one new ID relative to the
  preceding chronological snapshot. Live counts range from 1,030 to 2,043,
  totaling 147,520 dot products per method per batch. The seed is 20261227
  with separate streams for releases, document vectors, cutoffs and queries.
- **Baseline.** The generator supplies contiguous sorted release times and
  vectors grouped by ID. This gives the baseline its layout for free. One
  binary predecessor search per ID finds the last eligible release. That
  operation suffices here because revision order follows release order.
  Both methods widen to binary64 before each multiplication, accumulate in
  coordinate order and maintain a bounded heap with lexical ID tie-breaking.
- **Checks.** Each case has one warmup pair and seven timed pairs, alternating
  method order. Timers include result allocation and exclude archive generation,
  index construction and comparison. Every pair asserts identical original
  row positions and scores across the full top 10. This covers 1,152
  query/case combinations, each executed eight times. The CSV repeats a
  case's single build time on each sample row.
- **Memory.** The largest case has 131,072 vectors of width 768. Each layout
  stores 384 MiB of coordinates. The benchmark keeps both layouts resident.
  The primary run peaked at about 787 MiB for the process, measured via
  Linux `ru_maxrss`. The tree additionally stores two endpoint postings
  per version and a node per nonempty interval group.

The methods differ in both temporal lookup and data placement. These
results measure the combined effect. They do not predict speedups over
approximate nearest-neighbor systems, GPU search or a materialized matrix
for one fixed snapshot. There is no embedding model in this benchmark.

## Reproduce

Run from the repository root. The recorded runs used `taskset -c 8` before
each executable invocation. Choose an available core locally or omit
pinning.

```sh
cargo build --locked --release --example retrieval_bench
mkdir -p target/benchmarks
target/release/examples/retrieval_bench > target/benchmarks/primary.csv
target/release/examples/retrieval_bench --adjacent > target/benchmarks/adjacent.csv
```

The [benchmark source](../examples/retrieval_bench.rs) has no external
dependencies. Running it is optional and separate from routine CI.
