# Auditing a batch of uncertain releases

How many different source revisions could a decision have used? The
[Rust sweep](../docs/bounds.md#why-a-sweep-works) answers that question
while checking the source each decision actually used. The independent
[DuckDB query](../checks/bounds_oracle.sql) joins eligible revisions to
each claim and resolves revision priority and deletions with SQL windows.

| History | Claims | Method | Median time | Peak process memory |
| --- | ---: | --- | ---: | ---: |
| 15,941 revisions | 16 | Polars adapter + Rust | 4.61 ms | 123 MiB |
| 15,941 revisions | 16 | DuckDB SQL | 4.86 ms | 153 MiB |
| Same history | 16,384 | Polars adapter + Rust | 12.95 ms | 146 MiB |
| Same history | 16,384 | DuckDB SQL | 172.35 ms | 345 MiB |
| 262,144 overlapping releases | 262,144 | Polars adapter + Rust | 272.64 ms | 576 MiB |

For 16 claims the time ranges overlap. With 16,384 claims the sweep
reuses visibility changes across queries. Both implementations returned
the same status, row count and possibility of no match for every claim.
The larger batch had **10,264 certain, 3,808 ambiguous and 2,312
impossible** claims.

## Reproduce

Run in a fresh virtual environment with Python 3.11 and a release build.
The [raw results](bounds.jsonl) include all nine measurements and output
checksums. The [driver](bounds.py) checks the complete output on every
repetition. There are no timing thresholds in CI.

```sh
python -m pip install '.[bench]'
python -m benchmarks.bounds smoke --repeats 1
python -m benchmarks.bounds few batch overlap --repeats 9
```

Measured on Apple M5, 24 GB, macOS 26.4, Rust 1.101.0, Python 3.11.5,
Polars 2.2.0, DuckDB 2.0.1, NumPy 2.4.6 and PyArrow 27.0.0. Each method
runs in a new process with one thread each for Polars, DuckDB and OpenBLAS.
Times exclude data generation, database connection, Arrow registration and
one warm-up. The Rust time includes Python input conversion, validation,
building the sweep and returning a Polars frame. SQL assumes validated
data and includes planning, execution and returning a Polars frame.
Memory is peak resident size for the process including imported libraries,
input generation and retained output. These results describe this query,
machine and distribution. They do not establish a general speed ratio.

## Inputs and checks

The two comparisons use the [same generator](compare.py) with seed
20261227, 256 entities, 32 events each and two revisions per event. The
reference chooses the winner with exact times before unknown releases
are dropped. We widen each known release by 0–6 ticks on the left and
0–10 ticks on the right. Every seventh position with a non-null claim
gets an invalid revision number. `few` takes the first 16 probes of
`batch`. We compare digests of all three output columns in query order.

The overlap case has one entity and N live events. Every release interval
straddles the knowledge cutoff. For the query covering the first i events,
any one of those i events can win and all can be absent. The driver checks
this formula at every prefix. There are **34,359,869,440** possible
query-row pairs for N = 262,144. The sweep returns one count and decision
per query. We used the formula alone for this case and did not time a SQL
cross product.
