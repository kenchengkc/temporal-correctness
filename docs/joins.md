# Point-in-time feature joins

**Which record could a model have used on July 15, 2025?** The latest
published US real GDP growth estimate was **−0.5% for Q1**. Taking the
last revision per quarter in the sample and joining on quarter end gives
**+3.8% for Q2**. That figure came out on September 25.

The Rust engine checks both when the quarter ended and when the estimate
became available. Use it from Python or Polars, or audit a Parquet table.

[![Interactive replay comparing the available GDP estimate with the future revision](https://raw.githubusercontent.com/kenchengkc/temporal-correctness/fc2773da53807576685d823663dff9adf132b0e6/docs/replay.png)](https://kenchengkc.github.io/temporal-correctness/gdp.html)

[Open the replay](https://kenchengkc.github.io/temporal-correctness/gdp.html) or
[download it](https://github.com/kenchengkc/temporal-correctness/raw/refs/heads/main/docs/replay.html)
as one offline file. Move the publication clock by a second across
the September release, then switch quarters. [Data, sources and clock
assumptions](../examples/vintages/README.md) · [Index design](design.md) ·
[Measurements](../benchmarks/joins.md) · [Audit a feature table](audit.md)

## Try it

Use Python 3.11+ and Rust 1.89+. Run from the repository root in a virtual
environment.

```sh
python -m pip install '.[polars]'
python -m examples.vintages
```

The replay checks 183 daily decisions against a scan of seven rows.
Joining on quarter end alone gets 177 wrong for these six BEA releases
and this date range.

To start with just the Python standard library, run `python replay.py` and
`python -m unittest`. The [reference scan](reference.md) also includes
a failure minimizer. The Rust core has no runtime dependencies.

## Query two clocks independently

```python
from revision_index import History, Revision, Timeline, Timestamp


def t(seconds):
    return Timestamp(seconds, "s")


rows = [
    Revision("X", "A", 1, t(10), t(12), 101),
    Revision("X", "B", 1, t(20), t(21), 200),
    Revision("X", "A", 2, t(10), t(24), 109),
    Revision("X", "B", 2, t(20), t(30), deleted=True),
]

history = History(rows, unit="s")
assert history.lookup("X", event_cutoff=10, known_at=11) is None
assert history.lookup("X", event_cutoff=10, known_at=12) == 0
assert history.lookup("X", event_cutoff=10, known_at=24) == 2
assert history.lookup_many(["X", "X"], [25, 30]) == [1, 2]

timeline = Timeline(rows, unit="s")
assert timeline.changes("X") == [(12, 0), (21, 1), (30, 2)]
```

Each lookup returns a **zero-based source position** or `None`. With both
cutoffs at 24, B still wins despite A's correction. Deleting B at 30
exposes the corrected A. A null payload still counts as a match.
`history.unknown("X")` lists positions excluded for unknown availability.

| Workload | API | What is stored |
| --- | --- | --- |
| One inspection or a small test | [historical_join](../python/temporal_correctness/__init__.py) | Direct Python scan |
| Repeated independent cutoffs | [History](../src/history.rs) | Shared tree versions by availability |
| Same cutoff for both clocks | [Timeline](../src/timeline.rs) | Only changes to the winning row |
| Existing feature table | [revision-audit](audit.md) | Row-level evidence of incorrect lineage |

Both cutoffs are inclusive. Pick the highest visible revision per event,
drop winning tombstones, then take the latest event. The lexicographically
greatest event ID wins time ties. Event times must stay fixed across
revisions. See the [correctness argument and bounds](design.md).

## Check a pipeline

```sh
python -m examples.vintages.claims gdp-demo
revision-audit gdp-demo/revisions.parquet gdp-demo/claims.parquet --unit s --out gdp-demo/audit.parquet
```

The example intentionally exits **1** with 177 late releases and 6 correct
rows. A clean table exits 0. [Input schemas and diagnostics](audit.md)

## Performance and verification

On a Linux VM, grouping a million shuffled probes by entity and sorting by
knowledge time cut median Rust lookup time from **1,976 ms to 343 ms**
for one heavily revised series. Both paths took about **285 ms** on sorted
probes. These timings exclude the build. The [benchmarks](../benchmarks/joins.md)
also cover setup, Python batches, peak memory and a workload where Polars
was fastest at replaying precomputed change points.

```sh
cargo test --locked
cargo run --release --example exhaustive -- 3 2
python -m pip install '.[test]'
python -m pytest -q
python -m examples.vintages --all-orders
python -m benchmarks.compare smoke --repeats 1
```

[Verification guide](verification.md) · [Independent SQL oracle](../checks/oracle.sql)

The index is immutable and lives in memory. The Polars adapter copies
source columns. Measure memory on representative data before scaling up.
Verify publication times and history coverage separately.
