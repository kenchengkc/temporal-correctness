# Audit uncertain release times

Which quarterly report could a decision have used if the archive kept only
the release date? Two reports from the same issuer arrived two minutes
apart. At 16:48 the first was the newest report on record. Moving both
arrivals to midnight picks the second. Moving both to the end of the day
picks an older report. [Replay the filing history](../examples/filing_clocks).

The audit takes an inclusive interval for each release and checks a claim
against **every allowed assignment of release times**. It compares source
identities, even when their values are equal.

| `audit_status` | Meaning |
| --- | --- |
| `certain` | The claim wins under every assignment. |
| `ambiguous` | It can win, and at least one other outcome can win too. |
| `impossible` | It cannot win under any assignment. |

`possible_rows` counts distinct live (event ID, revision) winners.
`no_match_possible` says whether the answer can be empty. A claim can be
impossible even if there are several possible winners.

## Run a three-row audit

Install the [Polars extra](joins.md#try-it). Here the event clock is fixed
at 1. The newer event is published between ticks 2 and 3 and deleted
between 3 and 4. All three claims say the newer event won.

```python
import polars as pl
from revision_index.bounds import audit_bounds

rows = pl.DataFrame(
    {
        "entity": ["X", "X", "X"],
        "event_id": ["old", "new", "new"],
        "revision": [1, 1, 2],
        "event_time": [0, 1, 1],
        "earliest": [1, 2, 3],
        "latest": [1, 3, 4],
        "value": [8, 8, None],
        "deleted": [False, False, True],
    }
)
claims = pl.DataFrame(
    {
        "entity": ["X"] * 3,
        "event_cutoff": [1] * 3,
        "known_at": [1, 3, 4],
        "used_event_id": ["new"] * 3,
        "used_revision": [1] * 3,
    }
)
result = audit_bounds(rows, claims, unit="s")
assert result["audit_status"].to_list() == ["impossible", "ambiguous", "impossible"]
assert result["possible_rows"].to_list() == [1, 2, 1]
assert not result["no_match_possible"].any()
rows.write_parquet("intervals.parquet")
claims.write_parquet("claims.parquet")
```

At tick 3 the new event is guaranteed to have arrived. Its deletion may
also have arrived. If so, the older event wins. Both values are 8, so a
value check would miss the change of source.

```sh
revision-audit intervals.parquet claims.parquet --unit s --bounds --out audit.parquet
```

The command exits 1 for this example. Exit 0 requires all claims to be
certain. Invalid input or an existing output path gives exit 2.
The output keeps every claim column in input order and adds the three
fields above. Rust callers can use [bounds::audit](../src/bounds.rs) directly.

## Input and scope

Use the [lineage schema](audit.md#input-contract), replacing `available_at`
with two **non-null** columns `earliest` and `latest`. All clocks use one
unit and dtype. If a column contains UTC nanoseconds, pass `unit="ns"`.
Set both used fields to null to claim no match. Omitting `known_at` sets
it equal to `event_cutoff`. Duplicate identities must have identical
bounds, value, deletion flag and event time. Identical copies count once.

- A point interval is an exact release. Every revision must arrive by its
  upper bound. Unknown availability with no finite guarantee belongs in
  the [exact-time audit](audit.md), where missing timestamps are excluded.
- A date must be converted in the source time zone. At second precision,
  use local midnight through the tick before the next local midnight.
  Daylight saving transitions can make this a 23- or 25-hour interval.
- Each revision may arrive independently. A batch identifier or a known
  publication order could rule out some schedules. Claims are assessed
  individually. Two ambiguous rows may require incompatible schedules.
- These are feasibility statements. There is no assumed distribution of
  releases. A result depends on the completeness of the supplied history
  and the validity of its intervals.

## Why a sweep works

Fix an entity and a knowledge tick `k`. Within one event, revision `r` can
win if and only if both conditions hold.

1. Its earliest tick is at most `k`.
2. Every higher revision has a latest tick greater than `k`.

Necessity follows from revision priority. For sufficiency, release `r`
at its earliest tick and every higher revision at its latest. A reverse
scan of revision numbers gives each row an exclusive deadline, the minimum
latest tick among higher revisions. The highest revision has no deadline.
This also handles simultaneous releases without adding one to a timestamp.

An event can disappear if nothing has to have arrived yet or if a deletion
can win. Sort events by (event time, event ID) and restrict the search to
the prefix ending at the event cutoff. The newest event that cannot
disappear rules out all older winners. Call its position the **barrier**.
At or after that position every possible live revision can win, since
all events ahead of it can disappear independently. With no barrier, no
match is also possible.

The [Rust implementation](../src/bounds.rs) sweeps release changes and
claims in knowledge-time order. Its segment tree stores a barrier and a
live winner count per range. When combining adjacent ranges, a barrier
in the newer range discards the older range. Otherwise the counts add.
A prefix query gives the total and the barrier. The claimed row's rank
and release window determine whether it is among the winners.

For N input rows and Q claims this takes O((N + Q) log(N + Q)) expected
time and O(N + Q) space, treating key comparisons and hashing as constant
cost. It never constructs the cross product of queries and possible winners.

## Independent checks

The [enumerator](../examples/exhaustive_bounds.rs) chooses an actual
release tick for every row, scans all visible revisions and records the
set of winning identities. Each slot is absent, live or deleted, with
one of six closed intervals over −1, 0 and 1 for a present row. It checks
25 pairs of cutoffs, every present identity, a missing ID and no match.

```sh
cargo run --locked --release --example exhaustive_bounds -- 2 2
cargo run --locked --release --example exhaustive_bounds -- 3 2
cargo run --locked --release --example exhaustive_bounds -- 2 3
python -m pytest -q tests/integration/test_bounds_oracle.py
```

The first run is the CI check. The two larger runs each passed 4,826,809
histories, 85,766,121 concrete schedules and 909,667,850 claim checks.
The first of those larger runs includes a tie between event times. The
second allows a third revision. For a failure at case 42 in the first
large run, append `42 43` to its command to replay just that case.

A separate [DuckDB query](../checks/bounds_oracle.sql) computes outcomes
per claim with window functions. It assumes validated input, unique query
IDs and integer ticks. Cast UTC timestamps to ticks before exporting to
Arrow to preserve nanoseconds. See the [comparison](../benchmarks/README.md)
for timing and memory checks.
