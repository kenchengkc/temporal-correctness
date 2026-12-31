"""Compare a grouped Polars as-of join with the Python reference."""

from collections.abc import Iterable
from typing import Literal

import polars as pl

from temporal_correctness import Match, Result, Revision, Timestamp, validated_history

EntityType = type[pl.String] | pl.Enum
Engine = Literal["in-memory", "streaming"]


def polars_join(
    rows: Iterable[Revision],
    entity: str,
    cutoff: Timestamp,
    *,
    query_dtype: EntityType = pl.String,
    history_dtype: EntityType = pl.String,
    engine: Engine = "in-memory",
) -> Result:
    """Resolve published revisions across all entities, then join by entity and time."""
    published = []
    unknown: set[tuple[str, int]] = set()
    for row in validated_history(rows, entity, cutoff):
        if row.available_at is None:
            if row.entity == entity:
                unknown.add((row.event_id, row.revision))
        elif row.available_at.ticks <= cutoff.ticks:
            published.append(row)

    query = pl.LazyFrame(
        {"entity": [entity], "cutoff": [cutoff.ticks]},
        schema={"entity": query_dtype, "cutoff": pl.Int64},
    )
    # Polars 1.32 streaming can substitute event_time for a projected
    # with_row_index column after join_asof. Carry a real input column.
    history = pl.LazyFrame(
        [
            (r.entity, r.event_time.ticks, r.event_id, r.revision, r.deleted, i)
            for i, r in enumerate(published)
        ],
        schema={
            "entity": history_dtype,
            "event_time": pl.Int64,
            "event_id": pl.String,
            "revision": pl.UInt64,
            "deleted": pl.Boolean,
            "source": pl.get_index_type(),
        },
        orient="row",
    )
    snapshot = (
        history.sort("revision")
        .unique(["entity", "event_id"], keep="last")
        .filter(~pl.col("deleted"))
        .sort("event_id")
        .unique(["entity", "event_time"], keep="last")
        .sort("event_time")
    )
    joined = query.join_asof(
        snapshot,
        left_on="cutoff",
        right_on="event_time",
        by="entity",
        strategy="backward",
        check_sortedness=False,
    )
    position = joined.select("source").collect(engine=engine).item()
    if position is None:
        return Result(None, frozenset(unknown))
    winner = published[position]
    return Result(Match(winner.event_id, winner.revision, winner.value), frozenset(unknown))
