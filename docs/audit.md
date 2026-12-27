# Audit an existing feature table

A feature value can be numerically correct and still have the wrong
provenance. Record the event ID and revision alongside each feature.
The audit checks that lineage against the complete history. It cannot
infer the source from a value or recover missing publication logs.

## Input contract

The [Polars adapter](../python/revision_index/polars.py) and Parquet command
use these columns. Integer times use the unit specified by the caller. You
can instead supply Polars UTC Datetime columns in ms, µs or ns. All times
must have the same dtype and unit. A timezone-naive timestamp, a mixed
unit, an enum key or an implicit null dtype fails validation.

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

Claims are probes with both used columns. Both must be null to declare
no match. Extra revision columns are ignored, including in duplicate checks.
For other payload types, pass an explicitly typed null Int64 value column
and use the returned positions to gather your payloads. Ensure any copies
agree on those extra payloads. The first matching copy wins.

## Try it on 183 decisions

After installing the Polars extra, run these commands from the repository root.

```sh
python -m examples.vintages.claims gdp-demo
revision-audit gdp-demo/revisions.parquet gdp-demo/claims.parquet --unit s --out gdp-demo/audit.parquet
```

The example deliberately builds a leaky feature by taking the last revision
per quarter before joining on quarter end. The second command exits with 1
and prints the following summary.

```json
{"mismatches": 177, "rows": 183, "status": {"late_release": 177, "ok": 6}}
```

A clean table exits with 0, a mismatch exits with 1, and invalid inputs or
an output path that already exists exit with 2. The optional output keeps
probe order and all original claim columns, plus the expected source row,
matched fields, actual claimed times and a reason. It can include future
information. Keep the audit artifact out of training data.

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

An absent publication log is a data quality finding. It does not establish
that publication actually occurred late. Conversely, a successful audit
certifies agreement with this history and rule only. It does not validate
clock accuracy, universe selection, feature computation or labels.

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
