# Rolling features as they were known

A three-month feature can change long after the third month ends.
The [payroll replay](../examples/payroll) shows how the estimate for
June through August 2007 went from +133,000 to −39,000 and back to +21,000.
Computing rolling sums after keeping only the latest rows loses that history.

## Try it in Polars

From a checkout, install with `python -m pip install '.[polars]'`.
Here the first event was corrected at tick 4. The second was withdrawn
at tick 5. The interval stays fixed as the publication cutoff moves.

```python
import polars as pl
from revision_index.polars import aggregate_windows

rows = pl.DataFrame(
    {
        "entity": ["x", "x", "x", "x"],
        "event_id": ["a", "b", "a", "b"],
        "revision": [1, 1, 2, 2],
        "event_time": [1, 2, 1, 2],
        "available_at": [2, 3, 4, 5],
        "value": [5, 3, -7, None],
        "deleted": [False, False, False, True],
    }
)
probes = pl.DataFrame(
    {
        "entity": ["x"] * 4,
        "event_start": [1] * 4,
        "event_cutoff": [2] * 4,
        "known_at": [3, 4, 5, 1],
    }
)
out = aggregate_windows(rows, probes, unit="s")
assert out["window_sum"].to_list() == [8, -4, -7, None]
assert out["window_count"].to_list() == [2, 2, 1, 0]
```

Each result preserves the original probe columns and order. The three
appended columns distinguish a missing feature from a measured zero.

| Column | Type | Meaning |
| --- | --- | --- |
| `window_count` | UInt32 | Live events, including those with null values |
| `window_valid` | UInt32 | Live events with non-null values |
| `window_sum` | Int128 | Exact total, null if `window_valid` is zero |

Use nonempty String keys, nonnegative Int64 or UInt64 revision numbers,
nullable Int64 values and Boolean deletion flags. All clocks use Int64
ticks or a single UTC Datetime type matching the supplied unit.
Only `available_at` and `value` may be null. Use fixed units such as
cents for fractional measurements. Unknown publication times never qualify.

Both event bounds and the independent `known_at` cutoff are inclusive.
Set `event_start` per probe for calendar intervals with different lengths.
An inverted interval is an error. Each event ID has one immutable event
time per entity. Distinct IDs at the same time all qualify. Identical copies
count once. Conflicting revisions fail even for unqueried entities.
The [Rust API](../src/windows.rs) uses the same rules.

## Execution

The [compiler](../src/build.rs) ranks events by time and ID. Only releases
that raise the highest known revision of an event reach the operator.
A winning deletion also advances that revision, so a delayed older row
cannot bring the event back.

For each entity the operator sorts probes by publication cutoff and
processes every release through that cutoff. It tracks the old source
position at each rank and adds the difference between the new and old
contributions to a Fenwick tree. Every leaf therefore represents exactly
the winning event at the probe time. Two prefix sums give the answer,
one through the right endpoint and one strictly before the left. No
timestamp arithmetic is needed, even for the minimum signed tick.

With N input rows and Q probes, the Rust batch uses O(N + Q) additional
space and O((N + Q) log(N + Q + 1)) time under bounded key and expected
hash costs. It never constructs the matching event/probe pairs. The
32-bit source limit and signed 64-bit values keep every sum inside i128.
For repeated queries that only need a single row, use [History](joins.md).

## Memory and verification

The eager adapter copies columns across Python. Try `partitions=8` on
large frames with many entities. It hashes each entity to a group, processes
groups sequentially and restores probe order. Full keys still determine
matches. The largest group determines the benefit. One heavily revised
entity cannot be split this way. Small inputs can be slower when partitioned.

[Timing and peak memory](../benchmarks/aggregate.md) ·
[Independent SQL check](../checks/window_oracle.sql) ·
[Exhaustive finite model](../examples/exhaustive.rs)
