# Audit an existing feature table

Different revisions can carry the same value. Record the event ID and
revision alongside each feature so the audit can check its source against
the full history. It cannot recover missing publication logs.

If your source gives a range of possible release times, use the
[interval audit](bounds.md) to separate definite errors from uncertain claims.

## Input contract

The [Polars adapter](../python/revision_index/polars.py) and Parquet CLI
accept `Int64` ticks in the specified unit or UTC `Datetime` columns in
ms, µs or ns. All time columns must share one dtype and unit. Validation
rejects timezone-naive timestamps, enum keys and implicit null dtypes.

| Table | Column | Type | Meaning |
| --- | --- | --- | --- |
| Both | entity | String | Grouping key |
| Revisions | event_id | String | Stable event identity within an entity |
| Revisions | revision | Int64 or UInt64 | Nonnegative logical order |
| Revisions | event_time | Time | Immutable per event |
| Revisions | available_at | Nullable time | First time this revision was usable |
| Revisions | value | Nullable Int64 | Used in duplicate checks |
| Revisions | deleted | Boolean | A winning tombstone removes the event |
| Probes | event_cutoff | Time | Inclusive event bound |
| Probes | known_at | Time, optional column | Inclusive availability bound, defaults to event_cutoff |
| Audit claims | used_event_id | Nullable String | Event actually used |
| Audit claims | used_revision | Nullable Int64 or UInt64 | Revision actually used |

Claims add both `used_*` columns to probes. Set both to null for no match.
Extra revision columns are ignored even in duplicate checks. For other
payload types, fill an explicit `Int64` value column with nulls and gather
payloads by source position. Check that duplicate payloads agree. The
first copy wins.

## Try it on 183 decisions

Install the [Polars extra](joins.md#try-it) and run from the repository
root. Choose a new directory for `gdp-demo`.

```sh
python -m examples.vintages.claims gdp-demo
revision-audit gdp-demo/revisions.parquet gdp-demo/claims.parquet --unit s --out gdp-demo/audit.parquet
```

The example takes the last revision per quarter before joining on quarter
end. That leaks later releases. The audit exits with 1.

```json
{"mismatches": 177, "rows": 183, "status": {"late_release": 177, "ok": 6}}
```

Exit codes are 0 for a clean table, 1 for mismatches and 2 for invalid
inputs or an existing output path. `--out` preserves claim order and all
columns, adding the expected source row, matched fields, claimed times
and a reason. **Keep this file out of training data.** It can contain
future information.

## Interpret a mismatch

Each row gets the first applicable reason.

| Status | Interpretation |
| --- | --- |
| ok | Both sides agree on no match, or the claimed identity wins |
| missing_match | No row claimed despite an eligible winner |
| unknown_revision | Claimed identity absent from this entity's history |
| future_event | Event time exceeds the event bound |
| unknown_availability | Claimed revision has no usable timestamp |
| late_release | Publication exceeds the knowledge bound |
| tombstone | Claim points directly at a deletion |
| non_winner | Row was eligible but lost to another event, correction or deletion |

Missing timestamps leave publication time unknown. A clean audit confirms
agreement with the supplied history and rule. Check clock accuracy,
universe selection, feature computation and labels separately.

## Reuse a Polars index

```python
import polars as pl
from revision_index.audit import audit
from revision_index.polars import FrameIndex

rows = pl.read_parquet("gdp-demo/revisions.parquet")
claims = pl.read_parquet("gdp-demo/claims.parquet")
index = FrameIndex(rows, unit="s")
corrected = index.join(claims.select("entity", "event_cutoff"))
print(corrected.select("source_row", "match_event_id", "match_revision").head())
print(audit(rows, claims, unit="s").group_by("audit_status").len())
```

`positions(probes)` returns nullable zero-based positions. `join(probes)`
adds those positions and `match_*` columns. A non-null source position
can have a null value. `unknown_rows()` returns each distinct revision
without availability once. Use `single_clock=True` when the cutoffs always
coincide. That mode rejects a separate `known_at` column. Its
`change_points()` output can be replayed on sorted probes by Polars.

```python
steps = FrameIndex(rows, unit="s", single_clock=True).change_points()
replayed = (
    claims.with_row_index()
    .sort("event_cutoff")
    .join_asof(steps, on="event_cutoff", by="entity", check_sortedness=False)
    .sort("index")
)
assert replayed["source_row"].equals(corrected["source_row"])
```

Both inputs are globally sorted by the time key before this grouped join.
Never remove null step positions. They terminate the previous match.
