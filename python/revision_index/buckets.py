"""Bounded time-series diagnostics for exact retrieval runs."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing
from typing import NotRequired, TypedDict, get_args

from .replay import Result, _accumulate, _empty_counts
from .retrieval import MAX_TICK, MIN_TICK, Status, _integer


class Bucket(TypedDict):
    """Inclusive tick bounds, replay counts and per-hit evidence statuses."""

    first: str
    last: str
    counts: dict[str, int]
    latest_status: dict[Status, int]
    observed_status: NotRequired[dict[Status, int]]


def _empty(slot: int, width: int, observed: bool) -> Bucket:
    result = Bucket(
        first=str(max(MIN_TICK, slot * width)),
        last=str(min(MAX_TICK, (slot + 1) * width - 1)),
        counts=_empty_counts(observed),
        latest_status=dict.fromkeys(get_args(Status), 0),
    )
    if observed:
        result["observed_status"] = dict.fromkeys(get_args(Status), 0)
    return result


def summarize_by_time(rows: Iterable[Result], *, bucket_ticks: int = 1) -> Iterator[Bucket]:
    """Group a replay stream by cutoff, anchored at tick zero.

    Input may be interleaved. Consume it completely before emitting the
    occupied intervals in chronological order. Keep up to 256 summaries
    in Python and spill to a temporary database for larger time series.
    """
    _integer(bucket_ticks, "bucket_ticks", 1, MAX_TICK)
    with closing(sqlite3.connect("")) as db:
        db.execute("PRAGMA cache_size=-2048")
        db.execute("CREATE TABLE buckets (slot INTEGER PRIMARY KEY, data TEXT NOT NULL)")
        pending: dict[int, Bucket] = {}

        def flush() -> None:
            db.executemany(
                "INSERT OR REPLACE INTO buckets VALUES (?,?)",
                ((slot, json.dumps(b)) for slot, b in pending.items()),
            )
            pending.clear()

        observed: bool | None = None
        for row in rows:
            if observed is None:
                observed = "observed" in row
            cutoff = int(row["cutoff"])
            _integer(cutoff, "cutoff", MIN_TICK, MAX_TICK)
            # Python floor division puts tick -1 in the preceding interval.
            # Store the slot because slot * width can underflow a signed tick.
            slot = cutoff // bucket_ticks
            if slot not in pending:
                if len(pending) == 256:
                    flush()
                stored = db.execute(
                    "SELECT data FROM buckets WHERE slot=?", (slot,)
                ).fetchone()
                pending[slot] = (
                    _empty(slot, bucket_ticks, observed)
                    if stored is None
                    else json.loads(stored[0])
                )
            bucket = pending[slot]
            _accumulate(bucket["counts"], row)
            for hit in row["latest"]:
                bucket["latest_status"][hit["status"]] += 1
            if "observed" in row:
                for hit in row["observed"]:
                    bucket["observed_status"][hit["status"]] += 1
        if observed is None:
            raise ValueError("expected at least one result")
        flush()
        for (data,) in db.execute("SELECT data FROM buckets ORDER BY slot"):
            yield json.loads(data)
