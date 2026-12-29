"""Check the declared source revisions of a materialized feature table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import polars as pl

    from . import Unit


def audit(revisions: pl.DataFrame, claims: pl.DataFrame, *, unit: Unit) -> pl.DataFrame:
    """Return claims in original order with the expected row and one diagnosis.

    The two used_* columns are jointly null for an asserted no-match. They
    identify lineage, not payloads: comparing value alone misses stale copies.
    """
    import polars as pl

    from .polars import FrameIndex, _claim_ids

    reserved = {"audit_status", "used_event_time", "used_available_at"}
    if conflicts := reserved.intersection(claims.columns):
        raise ValueError(f"output columns already exist: {sorted(conflicts)}")
    ids, rev = _claim_ids(claims)

    index = FrameIndex(revisions, unit=unit, single_clock="known_at" not in claims)
    expected = index.join(claims)
    # Probe only the canonical input snapshot. Validation established that
    # identical copies have identical clocks and deletion flags.
    keys = ["entity", "used_event_id", "used_revision"]
    records = index._source.select(
        "entity",
        pl.col("event_id").alias("used_event_id"),
        pl.col("revision").cast(pl.UInt64).alias("used_revision"),
        pl.col("event_time").alias("used_event_time"),
        pl.col("available_at").alias("used_available_at"),
        "deleted",
    ).unique(subset=keys)
    used = (
        claims.select(keys)
        .with_columns(pl.col("used_revision").cast(pl.UInt64))
        .join(records, how="left", on=keys, maintain_order="left", validate="m:1")
    )
    known = claims["known_at" if "known_at" in claims else "event_cutoff"]
    absent = ids.is_null()
    same = (expected["match_event_id"] == ids) & (
        expected["match_revision"].cast(pl.UInt64) == rev.cast(pl.UInt64)
    )
    # First applicable reason wins. A valid claimed row may have lost to a
    # later event, a correction, or a tombstone. Report these as non_winner.
    status = used.select(
        pl.when(absent & expected["source_row"].is_null())
        .then(pl.lit("ok"))
        .when(absent)
        .then(pl.lit("missing_match"))
        .when(pl.col("used_event_time").is_null())
        .then(pl.lit("unknown_revision"))
        .when(pl.col("used_event_time") > claims["event_cutoff"])
        .then(pl.lit("future_event"))
        .when(pl.col("used_available_at").is_null())
        .then(pl.lit("unknown_availability"))
        .when(pl.col("used_available_at") > known)
        .then(pl.lit("late_release"))
        .when(pl.col("deleted"))
        .then(pl.lit("tombstone"))
        .when(same)
        .then(pl.lit("ok"))
        .otherwise(pl.lit("non_winner"))
        .alias("audit_status")
    )
    return expected.hstack(
        [used["used_event_time"], used["used_available_at"], status.to_series()]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revisions", type=Path, help="source history (Parquet)")
    parser.add_argument("claims", type=Path, help="feature lineage (Parquet)")
    parser.add_argument("--unit", choices=("s", "ms", "us", "ns"), required=True)
    parser.add_argument(
        "--bounds",
        action="store_true",
        help="audit earliest and latest release ticks, requiring every claim to be certain",
    )
    parser.add_argument("--out", type=Path, help="new Parquet path for row-level evidence")
    args = parser.parse_args()
    try:
        import polars as pl
    except ImportError:
        parser.error("install revision-index with the polars extra")
    try:
        check = audit
        if args.bounds:
            from .bounds import audit_bounds

            check = audit_bounds
        result = check(
            pl.read_parquet(args.revisions), pl.read_parquet(args.claims), unit=args.unit
        )
        if args.out is not None:
            with args.out.open("xb") as output:
                result.write_parquet(output)
    except (OSError, ValueError, TypeError, OverflowError, pl.exceptions.PolarsError) as exc:
        parser.error(str(exc))
    counts = dict(result.group_by("audit_status").len().iter_rows())
    if args.bounds:
        print(json.dumps({"rows": len(result), "status": counts}, sort_keys=True))
        return int(counts.get("certain", 0) != len(result))
    errors = len(result) - counts.get("ok", 0)
    print(
        json.dumps(
            {"rows": len(result), "mismatches": errors, "status": counts}, sort_keys=True
        )
    )
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
