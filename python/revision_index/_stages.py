"""Separate publication, vector readiness, candidate generation and selection."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypedDict

from .disk import _OFFSET
from .retrieval import _identity, _time

if TYPE_CHECKING:
    from .replay import Evidence, Result, _Catalog


@dataclass(frozen=True, slots=True)
class Readiness:
    """First searchable tick for one published vector. None means still pending."""

    id: str
    revision: int
    ready_at: int | None


Outcome = Literal["pending", "ready", "missed", "dropped", "retrieved"]


class Repair(TypedDict):
    """One more revision made ready at release, in descending order of gain."""

    id: str
    revision: str
    gain: int
    ceiling_hits: int
    as_of_hits: int


class _ReadyTimes:
    """Validate all revisions, including ones outside the exact top k."""

    def __init__(
        self, db: sqlite3.Connection, catalog: _Catalog, records: Iterable[Readiness]
    ):
        self.db = db
        db.execute(
            "CREATE TABLE ready(id TEXT, rev INTEGER, tick INTEGER, "
            "PRIMARY KEY(id, rev)) WITHOUT ROWID"
        )
        count = 0
        for item in records:
            if not isinstance(item, Readiness):
                raise TypeError("expected Readiness records")
            _identity(item.id, item.revision)
            row = catalog.record(item.id, item.revision)
            if row is None or row.deleted or row.at is None:
                raise ValueError(
                    f"no published vector for {item.id!r} revision {item.revision}"
                )
            if item.ready_at is not None and _time(item.ready_at) < row.at:
                raise ValueError(f"ready_at precedes publication for {item.id!r}")
            try:
                db.execute(
                    "INSERT INTO ready VALUES (?,?,?)",
                    (item.id, item.revision - _OFFSET, item.ready_at),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    f"duplicate readiness for {item.id!r} revision {item.revision}"
                ) from exc
            count += 1
        # Each supplied key is unique and belongs to the input, so equality
        # proves coverage without retaining a second set of all document IDs.
        required = catalog.published_vectors()
        if count != required:
            raise ValueError(
                f"incomplete readiness log: expected {required} rows, got {count}"
            )

    def get(self, key: str, revision: str) -> int | None:
        row = self.db.execute(
            "SELECT tick FROM ready WHERE id=? AND rev=?", (key, int(revision) - _OFFSET)
        ).fetchone()
        if row is None:
            raise ValueError(f"missing readiness for {key!r} revision {revision}")
        tick: int | None = row[0]
        return tick


def _diagnose(
    row: Result, readiness: _ReadyTimes | None, candidates: list[Evidence] | None
) -> None:
    """Partition historical targets by their first missing stage."""
    observed = row.get("observed")
    returned = {(h["id"], h["revision"]) for h in observed or ()}
    ranks: dict[tuple[str, str], int] = {}
    counts: dict[str, int] = {}
    if candidates is not None:
        ranks = {(h["id"], h["revision"]): i for i, h in enumerate(candidates, 1)}
        if not returned.issubset(ranks):
            raise ValueError(f"observed hit outside candidate pool for {row['id']!r}")
        counts.update(
            candidate_hits=len(candidates),
            candidate_invalid=sum(h["status"] != "visible" for h in candidates),
            dropped_hits=0,
        )
    cutoff = int(row["cutoff"])
    if readiness is not None:
        counts.update(ready_hits=0, pending_hits=0)
        # Check even low-ranked hits. A contradictory log cannot support
        # an upper bound. Stale revisions remain separate lineage errors.
        for h in candidates if candidates is not None else observed or ():
            if h["status"] == "visible":
                tick = readiness.get(h["id"], h["revision"])
                if tick is None or tick > cutoff:
                    raise ValueError(
                        f"pending vector {h['id']!r} revision {h['revision']} "
                        f"appears in trace for {row['id']!r}"
                    )
    if observed is not None:
        counts["missed_hits"] = 0
    for h in row["as_of"]:
        pair = h["id"], h["revision"]
        if candidates is not None:
            h["candidate_rank"] = ranks.get(pair)
        if readiness is not None:
            tick = readiness.get(*pair)
            h["ready_at"] = str(tick) if tick is not None else None
            if tick is None or tick > cutoff:
                h["outcome"] = "pending"
                counts["pending_hits"] += 1
                continue
            counts["ready_hits"] += 1
        if observed is None:
            h["outcome"] = "ready"
        elif pair in returned:
            h["outcome"] = "retrieved"
        elif pair in ranks:
            h["outcome"] = "dropped"
            counts["dropped_hits"] += 1
        else:
            h["outcome"] = "missed"
            counts["missed_hits"] += 1
    row["stages"] = counts


class _Plan:
    """Count pending targets by revision in a disk-backed table."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        db.execute("PRAGMA cache_size=-2048")
        db.execute("PRAGMA temp_store=FILE")
        db.execute(
            "CREATE TABLE gains(id TEXT, rev INTEGER, n INTEGER, "
            "PRIMARY KEY(id, rev)) WITHOUT ROWID"
        )
        self.ready = 0
        self.total = 0

    def track(self, rows: Iterable[Result]) -> Iterator[Result]:
        for row in rows:
            counts = row.get("stages", {})
            if "ready_hits" not in counts:
                raise ValueError("backfill requires a readiness log")
            self.ready += counts["ready_hits"]
            self.total += len(row["as_of"])
            if counts["pending_hits"]:
                self.db.executemany(
                    "INSERT INTO gains VALUES (?,?,1) "
                    "ON CONFLICT(id,rev) DO UPDATE SET n=n+1",
                    (
                        (h["id"], int(h["revision"]) - _OFFSET)
                        for h in row["as_of"]
                        if h["outcome"] == "pending"
                    ),
                )
            yield row

    def repairs(self) -> Iterator[Repair]:
        ceiling = self.ready
        for key, rev, gain in self.db.execute(
            "SELECT id,rev,n FROM gains ORDER BY n DESC,id,rev"
        ):
            ceiling += gain
            yield Repair(
                id=key,
                revision=str(rev + _OFFSET),
                gain=gain,
                ceiling_hits=ceiling,
                as_of_hits=self.total,
            )


def backfill(rows: Iterable[Result]) -> Iterator[Repair]:
    """Rank equal-cost repairs for fixed queries and exact top-k overlap.

    Removing vectors cannot push a surviving top-k hit out of the top k.
    Each pending target contributes to exactly one revision, so gains add.
    The ceiling assumes perfect retrieval over all ready, current vectors.
    """
    with closing(sqlite3.connect("")) as db:
        plan = _Plan(db)
        for _ in plan.track(rows):
            pass
        yield from plan.repairs()
