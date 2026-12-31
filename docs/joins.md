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

## Match a target inside a historical snapshot

`history.nearest("X", 16, event_cutoff=25, known_at=24)` returns
position 1 in the example above. B at time 20 is closer to 16 than A at
time 10. Moving the publication cutoff to 30 removes B and returns the
corrected A at position 2. The target is a preference. Both cutoffs
remain hard limits.

The index checks the last live event through the target and the first
live time after it. Equal distances favor the later time. At a tied
time the largest live ID wins. A lookup needs at most three tree searches
and no extra stored versions. Distances use the full unsigned range.
A target at or beyond the event cutoff reduces to a backward lookup.

On [4,689 SEC filing pairs](../examples/filing_pairs) this reproduces
the stored comparison IDs. Some are months away from the target.
In Polars, use `FrameIndex.join_nearest` to leave distant matches empty.

```python
import polars as pl
from revision_index.polars import FrameIndex

source = pl.DataFrame(
    {
        "entity": ["X", "X"],
        "event_id": ["A", "B"],
        "revision": [1, 1],
        "event_time": [10, 20],
        "available_at": [12, 21],
        "value": [101, 200],
        "deleted": [False, False],
    }
)
probes = pl.DataFrame(
    {
        "entity": ["X", "X"],
        "target": [16, 16],
        "event_cutoff": [25, 25],
        "known_at": [20, 21],
    }
)
index = FrameIndex(source, unit="s")
assert index.join_nearest(probes)["source_row"].to_list() == [0, 1]
bounded = index.join_nearest(probes, tolerance=4)
assert bounded["match_value"].to_list() == [None, 200]
```

Use the two-clock index and supply all three time columns in the source
clock type. The tolerance is an inclusive distance in ticks. Before B
arrives, A is six seconds from the target. At publication, B is exactly
four seconds away and qualifies. On the SEC sample a seven-day limit
keeps 829 quarterly matches and excludes the 301 distant ones.

For a feature that combines more than one event, see the
[rolling window operator](windows.md).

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
