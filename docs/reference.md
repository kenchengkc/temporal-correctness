# The reference scan

Which record could a model have used at 16:05 UTC? The reference scan
checks when the event happened and when each revision became available.

## Replay the correction

Run from the repository root with Python 3.11+ and the standard library.

```sh
python3 replay.py
python3 -m unittest
```

All three records are from the same day in UTC.

| Entity | Event | Revision | Event time | Available at | Value |
| --- | --- | ---: | --- | --- | ---: |
| ABC | E1 | 1 | 16:00 | 16:01 | 101 |
| ABC | E1 | 2 | 16:00 | 16:15 | 109 |
| XYZ | E2 | 1 | 16:04 | 16:04 | 202 |

At 16:00, ABC has no visible record. At 16:05, the answer is **E1 revision 1,
value 101**. XYZ belongs to another entity. At exactly 16:15, **E1 revision 2,
value 109** becomes visible.

Run `python3 replay.py --event-time-only` to treat each revision as
available at its event time. This leaks 109 at both early cutoffs and
exits with status 1. For each mismatch the script finds the smallest
subset preserving both answers. The 16:05 failure needs both ABC rows.
Without revision 1 the expected answer would be no match.

## Query a history

```python
from replay import CORRECTION, at
from temporal_correctness import historical_join

result = historical_join(CORRECTION, "ABC", at(5))  # 16:05 UTC
print(result.match)  # Match(event_id='E1', revision=1, value=101)
```

[The scan](../python/temporal_correctness/__init__.py) applies three rules.

1. Keep the requested entity's rows with both times at or before the cutoff.
   Exclude rows with unknown availability and report their
   `(event_id, revision)` pairs in `result.unknown_availability`.
2. Choose the highest visible revision per event. If it marks a deletion,
   remove that event. Dropping deletions earlier would bring back stale data.
3. Choose the latest remaining event by event time, breaking ties with the
   lexicographically largest event ID. Return `None` for no match.

Use nonempty string IDs and `Timestamp(ticks, unit)` with integer ticks
since the Unix epoch in UTC. Convert inputs and cutoff to one unit
(`s`, `ms`, `us`, or `ns`). Values are integers or `None`.
Only `deleted=True` marks a deletion.

Each entity and event pair has one immutable event time. Revisions are
nonnegative integers that increase in logical order. They can arrive out of
order. Identical copies are harmless. Conflicting copies of a revision raise
an error, even outside the cutoff. Validating the whole input takes linear
time and space per query.

For valid histories, edits to rows that remain unavailable or belong to
another entity must preserve the match. So must shuffling the input.
[Tests](../tests/reference/test_reference.py) compare event ID, revision
and value even when values repeat.

## Check Polars grouping keys

From the repository root, run the following in the Python environment
containing the Polars build you want to check. No Rust extension from
this repository is needed.

```sh
python -m checks.verify_polars
```

The [adapter](../checks/polars_asof.py) keeps **both entities** in the
published snapshot. It resolves revisions, deletions and time ties, then
asks Polars for a backward `join_asof` grouped by entity. It gathers the
payload by source position. The reference independently selects the winner.
Use signed 64-bit time ticks and unsigned 64-bit revision numbers.

For compatible keys, the check compares both entities at all three cutoffs
with strings and with each of the two matching Enum orders. For incompatible
keys it requests `[ABC, XYZ]` on the left and `[XYZ, ABC]` on the right at
16:05. Code zero means ABC on the left and XYZ on the right. A join that
compares just those codes swaps the two values.

| Local Polars build | Execution | Compatible results matching Python | Reversed Enums |
| --- | --- | ---: | --- |
| 2.2.0 wheel | In memory | 18/18 | Both entities swapped |
| 2.2.0 wheel | Streaming | 18/18 | Both entities swapped |
| [Fork b5f2a9e](https://github.com/kenchengkc/polars/commit/b5f2a9e984c88cf0e9b9bc3deb50944912e45336) | In memory | 18/18 | 2/2 rejected |
| Fork b5f2a9e | Streaming | 18/18 | 2/2 rejected |

The command checks the fork's specific `SchemaError` for incompatible
categories. It exits nonzero on a returned match or a different failure.
These runs used Python 3.11 on macOS with 32-bit row indexes. The fork
also reports version 2.2.0, so check the import path and native build.
See [Polars issue 31829](https://github.com/pola-rs/polars/issues/31829)
for the original report by bj-data-eng. This check exercises Polars
directly. The package's [FrameIndex](audit.md) requires string entity IDs.

### Generate and reduce cases

```sh
python -m checks.polars_cases --seed 0 --cases 32
python -m checks.polars_cases --seed 31829 --cases 1 --event-time-only
```

Each seed compares two entities, strings and aligned Enums, and both
execution modes. The generator shuffles histories with a fixed time tie
and a pending correction on one entity. The other has random competing
events, deletions, unknown publication times and large revision numbers.

The second command plants a leak and should exit 1. At seed 31829 with
Python 3.11 it reduces 22 inputs to the two revisions responsible.
On a mismatch, save standard output as JSON. It includes a replay command,
the reduced inputs, cutoff, query key, expected and observed results,
and software versions. The reducer tries removing each row again after a
successful deletion. At termination no single remaining row can be dropped
while preserving both results. A smaller subset could still exist.
