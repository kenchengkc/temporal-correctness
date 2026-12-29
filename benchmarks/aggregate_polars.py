"""Independent, vectorized Polars plan for the bounded-delay benchmark."""

from typing import Literal

import polars as pl


def _ranges(values: pl.DataFrame, start: pl.Series, end: pl.Series) -> pl.DataFrame:
    """Sum half-open row ranges by subtracting two prefix totals."""
    prefix = pl.concat([values.clear(n=1).fill_null(0), values]).select(pl.all().cum_sum())
    return prefix[end] - prefix[start]


def polars_windows(rows: pl.DataFrame, probes: pl.DataFrame) -> pl.DataFrame:
    """Use the observed publication delay bounds to avoid a full range join.

    The benchmark has an event every 10 ticks and delays in [-2, 17]. Only
    two events (at most eight revisions) per window can need individual checks.
    This plan assumes valid input and timestamp differences fitting Int64.
    """
    live = ~pl.col("deleted")
    fields = ["count", "valid", "value"]
    # Event numbers increase, so one cumulative maximum on (event, revision)
    # discards late older revisions. The low 64 bits hold the revision.
    order = pl.col("event").cast(pl.Int128) * (1 << 64) + pl.col("revision").cast(pl.Int128)
    updates = (
        rows.drop_nulls("available_at")
        .sort("entity", "event_time", "event_id", "available_at", "revision")
        .with_columns(event=pl.struct("entity", "event_id").rle_id())
        .filter(order == order.cum_max())
        .with_columns(
            count=live.cast(pl.Int64),
            valid=(live & pl.col("value").is_not_null()).cast(pl.Int64),
            value=pl.when(live)
            .then(pl.col("value").fill_null(0))
            .otherwise(0)
            .cast(pl.Int128),
        )
        .select(
            "entity",
            "event_time",
            "available_at",
            pl.when(pl.col("event").diff() == 0)
            .then(pl.col(fields).diff())
            .otherwise(pl.col(fields)),
        )
    )
    delay = updates["available_at"] - updates["event_time"]
    keys = updates.select(pl.struct("entity", "event_time")).to_series()

    def locate(cutoff: pl.Expr, side: Literal["left", "right"] = "right") -> pl.Series:
        target = probes.select(pl.struct("entity", cutoff.alias("event_time"))).to_series()
        return keys.search_sorted(target, side=side)

    # For t <= K - max_delay, every update at t is visible. For t > K - min_delay,
    # none can be visible. Within an entity, these boundaries delimit sorted ranges.
    lo = locate(pl.col("event_start"), "left")
    hi = locate(pl.min_horizontal("event_cutoff", pl.col("known_at") - delay.min())).clip(lo)
    mid = locate(pl.col("known_at") - delay.max()).clip(lo, hi)
    deltas = updates.select(fields)
    known = _ranges(deltas, lo, mid)

    # Expand only updates between the boundaries, preserving probe order.
    candidates = (
        pl.DataFrame(
            {
                "rank": pl.int_ranges(mid, hi, eager=True, dtype=pl.UInt32),
                "known": probes["known_at"],
            }
        )
        .explode("rank")
        .drop_nulls("rank")
    )
    ranks = candidates["rank"]
    visible = updates["available_at"].gather(ranks) <= candidates["known"]
    selected = deltas[ranks].select(pl.when(visible).then(pl.all()).otherwise(0))
    ends = (hi - mid).cum_sum()
    recent = _ranges(selected, ends.shift(1, fill_value=0), ends)
    return (known + recent).select(
        window_count=pl.col("count").cast(pl.UInt32),
        window_valid=pl.col("valid").cast(pl.UInt32),
        window_sum=pl.when(pl.col("valid") > 0).then(pl.col("value")),
    )
