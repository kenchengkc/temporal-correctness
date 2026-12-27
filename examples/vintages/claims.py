"""Write a deliberately leaky GDP feature table for the Parquet auditor."""

import argparse
from pathlib import Path

import polars as pl

from .__main__ import DAILY, SERIES, releases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory to create")
    args = parser.parse_args()
    rows = releases()
    source = pl.DataFrame(
        {
            "entity": [r.entity for r in rows],
            "event_id": [r.event_id for r in rows],
            "revision": [r.revision for r in rows],
            "event_time": [r.event_time.ticks for r in rows],
            "available_at": [r.available_at.ticks if r.available_at else None for r in rows],
            "value": [r.value for r in rows],
            "deleted": [r.deleted for r in rows],
        }
    )
    # A tempting shortcut: deduplicate by event BEFORE applying a historical
    # cutoff. This assigns every corrected value to dates before its release.
    latest = (
        source.sort("event_time", "revision")
        .unique("event_id", keep="last", maintain_order=True)
        .select(
            "event_time",
            pl.col("event_id").alias("used_event_id"),
            pl.col("revision").alias("used_revision"),
        )
    )
    claims = (
        pl.DataFrame({"entity": [SERIES] * len(DAILY), "event_cutoff": list(DAILY)})
        .sort("event_cutoff")
        .join_asof(latest, left_on="event_cutoff", right_on="event_time")
        .drop("event_time")
    )
    args.destination.mkdir()
    source.write_parquet(args.destination / "revisions.parquet")
    claims.write_parquet(args.destination / "claims.parquet")


if __name__ == "__main__":
    main()
