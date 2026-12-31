from collections.abc import Sequence
from typing import TypeAlias

Columns: TypeAlias = tuple[
    Sequence[str],
    Sequence[str],
    Sequence[int],
    Sequence[int],
    Sequence[int | None],
    Sequence[int | None],
    Sequence[bool],
]

def window_stats(
    columns: Columns,
    entities: Sequence[str],
    starts: Sequence[int],
    ends: Sequence[int],
    known: Sequence[int],
    positions: tuple[list[int], list[int]] | None,
) -> tuple[list[int], list[int], list[int | None]]: ...

class Native:
    def __init__(self, single: bool, columns: Columns) -> None: ...
    def lookup(self, entity: str, event: int, known: int) -> int | None: ...
    def nearest(self, entity: str, target: int, event: int, known: int) -> int | None: ...
    def nearest_many(
        self,
        entities: Sequence[str],
        targets: Sequence[int],
        events: Sequence[int],
        known: Sequence[int],
    ) -> list[int | None]: ...
    def lookup_many(
        self, entities: Sequence[str], events: Sequence[int], known: Sequence[int] | None
    ) -> list[int | None]: ...
    def unknown(self, entity: str) -> list[int]: ...
    def changes(self, entity: str) -> list[tuple[int, int | None]]: ...
    def stats(self) -> dict[str, int]: ...

class ReadyTimes:
    def __init__(self, ticks: list[int | None]) -> None: ...

class Vectors:
    def __init__(
        self,
        rows: list[tuple[str, int, int | None, bytes | None]],
        dimension: int,
    ) -> None: ...
    def search_many(
        self, queries: list[bytes], cutoffs: list[int], k: int
    ) -> list[list[tuple[int, float]]]: ...
    def search_with_readiness(
        self, queries: list[bytes], cutoffs: list[int], k: int, times: ReadyTimes
    ) -> list[tuple[list[tuple[int, float]], list[tuple[int, float]]]]: ...
    def count(self, cutoff: int) -> int: ...
    def stats(self) -> dict[str, int]: ...

class Scanner:
    def __init__(
        self, queries: list[bytes], cutoffs: list[int], dimension: int, k: int
    ) -> None: ...
    def push(
        self,
        block: list[tuple[int, int, int, int, bytes]],
        ready_at: list[int | None] | None = ...,
    ) -> None: ...
    def results(
        self, *, searchable: bool = ...
    ) -> list[tuple[int, list[tuple[int, float]]]]: ...

def finite_vector(data: bytes) -> bool: ...
def audit_bounds(
    rows: list[tuple[str, str, int, int, int, int, int | None, bool]],
    probes: list[tuple[str, int, int, tuple[str, int] | None]],
) -> list[tuple[str, int, bool]]: ...
