"""Audit source identities when a release timestamp was recorded at lower precision."""

from __future__ import annotations

import polars as pl

from . import Unit, _check_unit, _native
from .polars import _claim_ids, _column, _ids, _require


def audit_bounds(
    revisions: pl.DataFrame, claims: pl.DataFrame, *, unit: Unit
) -> pl.DataFrame:
    """Classify each claim over all independent release times in [earliest, latest].

    Use the revision-audit schema, replacing available_at with two non-null
    bounds. A claim may assert no match by leaving both used fields null.
    Counts refer to distinct live revision IDs and exclude the no-match outcome.
    """
    _check_unit(unit)
    _require(
        revisions,
        (
            "entity",
            "event_id",
            "revision",
            "event_time",
            "earliest",
            "latest",
            "value",
            "deleted",
        ),
    )
    _require(claims, ("entity", "event_cutoff"))
    schema = {
        "audit_status": pl.String,
        "possible_rows": pl.UInt64,
        "no_match_possible": pl.Boolean,
    }
    if conflicts := set(schema).intersection(claims.columns):
        raise ValueError(f"output columns already exist: {sorted(conflicts)}")

    dtype = revisions.schema["event_time"]
    if dtype != pl.Int64 and not (
        isinstance(dtype, pl.Datetime)
        and dtype.time_zone == "UTC"
        and dtype.time_unit == unit
    ):
        raise TypeError("event_time must be Int64 ticks or UTC Datetime in the given unit")

    def ticks(frame: pl.DataFrame, column: str) -> list[int]:
        return _column(frame, column, (dtype,)).cast(pl.Int64).to_list()

    revisions_col = _column(revisions, "revision", (pl.Int64, pl.UInt64))
    if (revisions_col < 0).any():
        raise ValueError("revision cannot be negative")
    rows = list(
        zip(
            _ids(revisions, "entity"),
            _ids(revisions, "event_id"),
            revisions_col.to_list(),
            ticks(revisions, "event_time"),
            ticks(revisions, "earliest"),
            ticks(revisions, "latest"),
            _column(revisions, "value", (pl.Int64,), nullable=True).to_list(),
            _column(revisions, "deleted", (pl.Boolean,)).to_list(),
            strict=True,
        )
    )
    ids, rev = _claim_ids(claims)
    used = [
        None if key is None else (key, number) for key, number in zip(ids, rev, strict=True)
    ]
    cutoffs = ticks(claims, "event_cutoff")
    known = ticks(claims, "known_at") if "known_at" in claims else cutoffs
    probes = list(zip(_ids(claims, "entity"), cutoffs, known, used, strict=True))
    assessments = _native.audit_bounds(rows, probes)
    return claims.hstack(pl.DataFrame(assessments, schema=schema, orient="row"))
