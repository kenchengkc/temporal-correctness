# The reference scan

Which record could a prediction have used at 16:05 UTC? This Python reference
checks both when an event happened and when each revision became available.

## Replay the correction

Run from the repository root with Python 3.11 or later. Both commands use only
the standard library.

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

To see the check catch a leak, run `python3 replay.py --event-time-only`.
This deliberately treats each revision as available at its event time. It
returns 109 at both early cutoffs and exits with status 1. For each mismatch,
the replay tries subsets of the three rows in increasing size, keeping the
same expected and observed answers. The 16:05 failure needs both ABC rows.
Removing revision 1 would change the expected answer to no match.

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

Use nonempty string IDs and `Timestamp(ticks, unit)` with integer ticks since
the Unix epoch in UTC. Choose one unit for the entire input and cutoff
(`s`, `ms`, `us`, or `ns`). Normalize mixed units before calling the scan.
Values are integers or `None`. Only `deleted=True` marks a deletion.

Each entity and event pair has one immutable event time. Revisions are
nonnegative integers that increase in logical order. They can arrive out of
order. Identical copies are harmless. Conflicting copies of a revision raise
an error, even outside the cutoff. Validating the whole input takes linear
time and space per query.

For valid histories, changing rows that remain unavailable at the cutoff,
changing another entity, or shuffling the input must preserve the selected
row. [The tests](../tests/reference/test_reference.py) check event ID, revision and value,
including cases where different rows carry the same value.
