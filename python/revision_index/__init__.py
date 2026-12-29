"""Point-in-time joins. Results are zero-based positions in the supplied rows."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Literal

from temporal_correctness import Revision as Revision
from temporal_correctness import Timestamp as Timestamp

from ._native import Native

if TYPE_CHECKING:
    from ._native import Columns

__all__ = ["History", "Revision", "Timeline", "Timestamp", "Unit"]

Unit = Literal["s", "ms", "us", "ns"]


def _check_unit(unit: Unit) -> None:
    if unit not in ("s", "ms", "us", "ns"):
        raise ValueError(f"unsupported time unit {unit!r}")


def _entity(key: str) -> None:
    if type(key) is not str:
        raise TypeError("entity must be a string")
    if not key:
        raise ValueError("entity cannot be empty")


def _tick(value: int) -> None:
    if type(value) is not int:
        raise TypeError("cutoffs must be integer ticks")


def _columns(rows: Iterable[Revision], unit: Unit) -> Columns:
    entities: list[str] = []
    ids: list[str] = []
    revisions: list[int] = []
    times: list[int] = []
    available: list[int | None] = []
    values: list[int | None] = []
    deleted: list[bool] = []
    for i, row in enumerate(rows):
        if not isinstance(row, Revision):
            raise TypeError(f"expected Revision at row {i}")
        if row.event_time.unit != unit or (
            row.available_at is not None and row.available_at.unit != unit
        ):
            raise ValueError(f"normalize time units at row {i} to {unit!r}")
        entities.append(row.entity)
        ids.append(row.event_id)
        revisions.append(row.revision)
        times.append(row.event_time.ticks)
        available.append(None if row.available_at is None else row.available_at.ticks)
        values.append(row.value)
        deleted.append(row.deleted)
    return entities, ids, revisions, times, available, values, deleted


class _Index:
    __slots__ = ("_native", "_unit")
    _single: bool

    def __init__(self, rows: Iterable[Revision], *, unit: Unit) -> None:
        _check_unit(unit)
        self._unit = unit
        self._native = Native(self._single, _columns(rows, unit))

    @property
    def unit(self) -> Unit:
        """The unit of every input and query timestamp."""
        return self._unit

    @property
    def stats(self) -> dict[str, int]:
        """Counts of entities, events, versions, internal nodes and unknown rows."""
        return self._native.stats()

    def unknown(self, entity: str) -> list[int]:
        """First source position of each revision with unknown availability."""
        _entity(entity)
        return self._native.unknown(entity)

    def _many(
        self,
        entities: Sequence[str],
        cutoffs: Sequence[int],
        known_at: Sequence[int] | None,
    ) -> list[int | None]:
        if isinstance(entities, str):
            raise TypeError("pass a sequence of entity IDs, not a single string")
        for entity in entities:
            _entity(entity)
        for tick in cutoffs:
            _tick(tick)
        if known_at is not None:
            for tick in known_at:
                _tick(tick)
        return self._native.lookup_many(entities, cutoffs, known_at)


class History(_Index):
    """Reusable two-clock index. Input row order is significant only for copies."""

    __slots__ = ()
    _single = False

    def lookup(
        self, entity: str, event_cutoff: int, known_at: int | None = None
    ) -> int | None:
        """Return the winning row index. Both bounds are inclusive."""
        _entity(entity)
        _tick(event_cutoff)
        if known_at is None:
            known_at = event_cutoff
        _tick(known_at)
        return self._native.lookup(entity, event_cutoff, known_at)

    def nearest(
        self, entity: str, target: int, *, event_cutoff: int, known_at: int
    ) -> int | None:
        """Closest eligible event to target. Prefer later times, then greater IDs."""
        _entity(entity)
        _tick(target)
        _tick(event_cutoff)
        _tick(known_at)
        return self._native.nearest(entity, target, event_cutoff, known_at)

    def lookup_many(
        self,
        entities: Sequence[str],
        event_cutoffs: Sequence[int],
        known_at: Sequence[int] | None = None,
    ) -> list[int | None]:
        """Match aligned columns in input order. Omit known_at for a shared cutoff."""
        return self._many(entities, event_cutoffs, known_at)


class Timeline(_Index):
    """Compact change points for queries with a single shared cutoff."""

    __slots__ = ()
    _single = True

    def lookup(self, entity: str, cutoff: int) -> int | None:
        """Return the row visible at cutoff or None when no event is live."""
        _entity(entity)
        _tick(cutoff)
        return self._native.lookup(entity, cutoff, cutoff)

    def lookup_many(
        self, entities: Sequence[str], cutoffs: Sequence[int]
    ) -> list[int | None]:
        """Match aligned columns in input order."""
        return self._many(entities, cutoffs, None)

    def changes(self, entity: str) -> list[tuple[int, int | None]]:
        """Return (tick, row index) changes. None clears the previous winner."""
        _entity(entity)
        return self._native.changes(entity)
