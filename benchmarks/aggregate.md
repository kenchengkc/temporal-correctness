# Rolling features with an independent publication cutoff

On one million windows, eight partitions reduced peak process memory
from **1,078.5 MiB to 505.4 MiB**. The partitioned run took 2.83 seconds
at the median. On 16,384 windows, partitioning cost more time and saved
less than 3 MiB. It is optional.

## Results during validation

One untimed warm-up and seven timed calls per worker. Times include
preparation and materializing the result. The ranges show the fastest
and slowest of the seven calls. Peak RSS is the high-water mark for the
whole worker, including imports, input generation, warm-up and checks.

| Input | Plan | Median (ms) | Range (ms) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: |
| Small | Revision Index | 22.7 | 16.9–31.9 | 133.3 |
| Small | Revision Index, 8 partitions | 26.7 | 19.6–42.3 | 130.7 |
| Small | Polars, bounded delay | 23.5 | 18.9–91.2 | 133.4 |
| Small | DuckDB, revision intervals | 33.3 | 30.1–42.2 | 171.2 |
| Wide | Revision Index | 3,071 | 2,491–3,715 | 1,078.5 |
| Wide | Revision Index, 8 partitions | 2,832 | 2,491–3,018 | 505.4 |
| Wide | Polars, bounded delay | 4,582 | 3,842–5,100 | 615.5 |
| Wide | DuckDB, revision intervals | 13,968 | 13,297–14,373 | 585.8 |

The [driver](aggregate.py) checks the live count, non-null count and sum
in original query order after every call. Each sum has a separate
missingness bit. All plans returned the same SHA-256 digest for each
workload. See the [independent correctness checks](../docs/verification.md)
for cases outside this generator.

## Repeat after validation

We repeated both workloads after the exhaustive checks finished. This
second session used the same CPU model, affinity, package versions,
input seed and release wheel. Other tenants on the shared host were
outside our control. The method with the lowest median changed on the
small input. The ordering on the wide input stayed the same.

| Input | Plan | Median (ms) | Range (ms) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: |
| Small | Revision Index | 18.2 | 16.7–28.0 | 132.9 |
| Small | Revision Index, 8 partitions | 22.9 | 19.3–35.8 | 130.5 |
| Small | Polars, bounded delay | 16.8 | 16.0–23.6 | 133.6 |
| Small | DuckDB, revision intervals | 27.5 | 26.5–35.2 | 170.6 |
| Wide | Revision Index | 2,083 | 2,023–2,733 | 1,094.3 |
| Wide | Revision Index, 8 partitions | 1,950 | 1,849–2,073 | 520.6 |
| Wide | Polars, bounded delay | 3,166 | 2,810–3,461 | 617.9 |
| Wide | DuckDB, revision intervals | 9,659 | 9,458–10,078 | 585.6 |

All four workers reproduced the original output digest for each input.

## Workload

| Input | Entities | Events per entity | Revisions per event | Rows | Windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 256 | 32 | 2 | 16,384 | 16,384 |
| Wide | 2,048 | 128 | 4 | 1,048,576 | 1,000,000 |

The [generator](compare.py) shuffles revisions, including late arrivals,
unknown publication times and deletions. Values range from −50 to 50
or are null. Events are ten ticks apart. Windows span 1 to 128 event
spacings. Knowledge cutoffs range from 12 ticks before to 41 ticks
after the event cutoff. Each query can see a different version of an event.

## Why these plans differ

- [Revision Index](../src/windows.rs) sorts queries by publication time
  within each entity. A Fenwick tree stores the contribution of each
  current revision. With eight partitions the [adapter](../python/revision_index/polars.py)
  copies fewer Python objects at once, then restores query order.
  Peak memory depends on the largest partition. A single hot entity
  stays in one partition.
- The [Polars plan](aggregate_polars.py) converts revisions to changes
  in totals. It uses the observed delay bounds to separate definitely
  published rows from those that need an individual check. Prefix
  subtraction handles the first set. The wide sample has delays of
  −2 to 17 ticks, so only two event times can be uncertain per query.
  A broader spread increases the number of checks. This plan assumes
  valid inputs and timestamp arithmetic that fits in Int64.
- The [DuckDB query](aggregate.py) computes a revision's expiry from the
  earliest publication of any higher revision, including tombstones.
  It joins active intervals to probes, groups the matches and restores
  order. Its cost depends on how many candidate pairs the join produces.

Each plan starts from the same eager Polars frames. Workers build their
own inputs and reuse them. Timings exclude input generation, process
startup and checksum calculation. DuckDB connection setup is outside
the timer. Arrow registration and result conversion are inside it.
The plans run sequentially in separate processes on shared hardware.
The timing ranges overlap on the small input. These measurements compare
specific plans on two distributions and do not predict a general speedup.

## Reproduce

[Measured code](https://github.com/kenchengkc/temporal-correctness/commit/08eb0c6c162797ffd0cbabe2b2920348479d50e4)
on Linux x86-64, AMD EPYC 9V74, Rust 1.101.0, Python 3.14.11,
Polars 2.2.0, DuckDB 2.0.1, PyArrow 27.0.0 and NumPy 2.6.0.
The release wheel was built with Maturin. Each plan used one thread.
Both runs pinned the workers to logical CPU 8.
Choose an available CPU on your machine, or omit `taskset`.

```sh
python -m pip install '.[bench]' polars==2.2.0 duckdb==2.0.1 pyarrow==27.0.0 numpy==2.6.0
taskset -c 8 python -m benchmarks.aggregate small --repeats 7
taskset -c 8 python -m benchmarks.aggregate wide --repeats 7
```
