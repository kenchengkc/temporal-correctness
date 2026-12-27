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

class Native:
    def __init__(self, single: bool, columns: Columns) -> None: ...
    def lookup(self, entity: str, event: int, known: int) -> int | None: ...
    def lookup_many(
        self, entities: Sequence[str], events: Sequence[int], known: Sequence[int] | None
    ) -> list[int | None]: ...
    def unknown(self, entity: str) -> list[int]: ...
    def changes(self, entity: str) -> list[tuple[int, int | None]]: ...
    def stats(self) -> dict[str, int]: ...
