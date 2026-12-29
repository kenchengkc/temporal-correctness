"""A reference scan for point-in-time historical joins."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Timestamp:
    """Integer ticks since the Unix epoch in UTC."""

    ticks: int
    unit: Literal["s", "ms", "us", "ns"]

    def __post_init__(self) -> None:
        if type(self.ticks) is not int:
            raise TypeError("timestamp ticks must be integers")
        if self.unit not in ("s", "ms", "us", "ns"):
            raise ValueError(f"unsupported timestamp unit {self.unit!r}")


def _check_id(name: str, key: str) -> None:
    if type(key) is not str:
        raise TypeError(f"{name} must be a string")
    if not key:
        raise ValueError(f"{name} cannot be empty")


@dataclass(frozen=True)
class Revision:
    entity: str
    event_id: str
    revision: int
    event_time: Timestamp
    available_at: Timestamp | None
    value: int | None = None
    deleted: bool = False

    def __post_init__(self) -> None:
        _check_id("entity", self.entity)
        _check_id("event_id", self.event_id)
        if type(self.revision) is not int:
            raise TypeError("revision must be an integer")
        if self.revision < 0:
            raise ValueError("revision cannot be negative")
        if not isinstance(self.event_time, Timestamp):
            raise TypeError("event_time must be a Timestamp")
        if self.available_at is not None and not isinstance(self.available_at, Timestamp):
            raise TypeError("available_at must be a Timestamp or None")
        if self.value is not None and type(self.value) is not int:
            raise TypeError("value must be an integer or None")
        if type(self.deleted) is not bool:
            raise TypeError("deleted must be a boolean")


@dataclass(frozen=True)
class Match:
    event_id: str
    revision: int
    value: int | None


@dataclass(frozen=True)
class Result:
    match: Match | None
    unknown_availability: frozenset[tuple[str, int]]


def validated_history(
    rows: Iterable[Revision], entity: str, cutoff: Timestamp
) -> Iterator[Revision]:
    """Validate a query and yield the entire history, including other entities."""
    _check_id("entity", entity)
    if not isinstance(cutoff, Timestamp):
        raise TypeError("cutoff must be a Timestamp")
    event_times: dict[tuple[str, str], Timestamp] = {}
    revisions: dict[tuple[str, str, int], Revision] = {}
    for row in rows:
        event = (row.entity, row.event_id)
        key = (*event, row.revision)
        if row.event_time.unit != cutoff.unit or (
            row.available_at is not None and row.available_at.unit != cutoff.unit
        ):
            raise ValueError(f"normalize time units for {key!r} to {cutoff.unit!r}")
        if event_times.setdefault(event, row.event_time) != row.event_time:
            raise ValueError(f"event time changed for {event!r}")
        if revisions.setdefault(key, row) != row:
            raise ValueError(f"conflicting revisions for {key!r}")
        yield row


def historical_join(rows: Iterable[Revision], entity: str, cutoff: Timestamp) -> Result:
    """Return the latest live event and IDs of revisions with unknown availability."""
    visible: dict[str, Revision] = {}
    unknown: set[tuple[str, int]] = set()
    for row in validated_history(rows, entity, cutoff):
        if row.entity != entity:
            continue
        if row.available_at is None:
            unknown.add((row.event_id, row.revision))
            continue
        if row.event_time.ticks > cutoff.ticks or row.available_at.ticks > cutoff.ticks:
            continue
        previous = visible.get(row.event_id)
        if previous is None or row.revision > previous.revision:
            visible[row.event_id] = row

    # A deletion must win its event before we exclude it from the final choice.
    latest = max(
        (row for row in visible.values() if not row.deleted),
        key=lambda row: (row.event_time.ticks, row.event_id),
        default=None,
    )
    match = Match(latest.event_id, latest.revision, latest.value) if latest else None
    return Result(match, frozenset(unknown))
