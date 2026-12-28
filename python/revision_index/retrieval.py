"""Exact top-k retrieval from a versioned collection. All times are integer ticks."""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real
from typing import Any, Literal, cast

from ._native import Vectors

MIN_TICK = -(1 << 63)
MAX_TICK = (1 << 63) - 1

Status = Literal["visible", "future", "deleted", "superseded", "unknown"]


def _integer(n: int, name: str, low: int, high: int) -> int:
    if type(n) is not int:
        raise TypeError(f"{name} must be an integer")
    if not low <= n <= high:
        raise ValueError(f"{name} outside [{low}, {high}]")
    return n


def _time(t: int) -> int:
    return _integer(t, "timestamp", MIN_TICK, MAX_TICK)


def _identity(key: str, version: int) -> None:
    if type(key) is not str or not key:
        raise ValueError("expected a nonempty document id")
    key.encode("utf-8")
    _integer(version, "revision", 0, 2**64 - 1)


def _coordinates(vector: Iterable[float]) -> bytes:
    # Capture one immutable native-endian buffer per vector. For float32
    # array inputs this also avoids constructing one Python object per scalar.
    if isinstance(vector, (str, bytes, bytearray)):
        raise TypeError("expected a vector of real numbers")
    # A masked array exports the underlying bytes, including hidden values.
    # Iterate those arrays so a masked coordinate is rejected as non-numeric.
    if not isinstance(vector, (list, tuple)) and not hasattr(vector, "mask"):
        try:
            view = memoryview(cast(Any, vector))
        except TypeError:
            pass
        else:
            with view:
                if view.ndim != 1:
                    raise ValueError("expected a one-dimensional vector")
                if view.itemsize == 4 and view.format in ("f", "@f", "=f"):
                    return view.tobytes()
    result = array("f")
    for x in vector:
        if isinstance(x, bool) or not isinstance(x, Real):
            raise TypeError("vector coordinates must be real numbers")
        result.append(float(x))
    return result.tobytes()


@dataclass(frozen=True, slots=True)
class Document:
    """One version. A null vector deletes the document until a newer live revision."""

    id: str
    revision: int
    available_at: int | None
    vector: Iterable[float] | None


@dataclass(frozen=True, slots=True)
class Hit:
    """One exact inner-product result, including its original input position."""

    id: str
    revision: int
    available_at: int
    row: int
    score: float


@dataclass(frozen=True, slots=True)
class _Record:
    id: str
    revision: int
    at: int | None
    deleted: bool
    pos: int


class VectorIndex:
    """Immutable in-memory index. Search the visible collection at an inclusive cutoff.

    Coordinates are stored as finite binary32 and scored in binary64.
    Normalize both sides before ingestion for cosine similarity. Unknown
    availability is never interpreted as time zero.
    """

    __slots__ = ("_native", "_rows")

    def __init__(self, documents: Iterable[Document], *, dimension: int) -> None:
        _integer(dimension, "dimension", 1, MAX_TICK)
        records: list[_Record] = []
        data = []
        for i, doc in enumerate(documents):
            if not isinstance(doc, Document):
                raise TypeError(f"expected Document at row {i}")
            _identity(doc.id, doc.revision)
            if doc.available_at is not None:
                _time(doc.available_at)
            vector = None if doc.vector is None else _coordinates(doc.vector)
            records.append(_Record(doc.id, doc.revision, doc.available_at, vector is None, i))
            data.append((doc.id, doc.revision, doc.available_at, vector))
        self._native = Vectors(data, dimension)
        self._rows = tuple(records)

    @property
    def stats(self) -> dict[str, int]:
        """Input counts, retained nonempty live versions and endpoint postings."""
        return self._native.stats()

    def count(self, cutoff: int) -> int:
        """Number of live document IDs at the cutoff."""
        return self._native.count(_time(cutoff))

    def search(self, vector: Iterable[float], *, cutoff: int, k: int = 5) -> list[Hit]:
        """Return at most k distinct IDs, descending by score, then ascending by ID."""
        return self.search_many([vector], [cutoff], k=k)[0]

    def search_many(
        self, vectors: Iterable[Iterable[float]], cutoffs: Iterable[int], *, k: int = 5
    ) -> list[list[Hit]]:
        """Search aligned query vectors and cutoffs in one native call."""
        _integer(k, "k", 0, MAX_TICK)
        return self._packed_search(
            [_coordinates(v) for v in vectors], [_time(t) for t in cutoffs], k
        )

    def _packed_search(
        self, vectors: list[bytes], ticks: list[int], k: int
    ) -> list[list[Hit]]:
        matches = self._native.search_many(vectors, ticks, k)
        return [self._hits(batch) for batch in matches]

    def _hits(self, batch: list[tuple[int, float]]) -> list[Hit]:
        hits = []
        for i, score in batch:
            r = self._rows[i]
            assert r.at is not None
            hits.append(Hit(r.id, r.revision, r.at, i, score))
        return hits
