"""Compare temporal top-k, row provenance and scores with an independent scan."""

import os
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from revision_index.disk import DiskIndex
from revision_index.replay import Query, replay
from revision_index.retrieval import Document, Hit, VectorIndex

MIN, MAX = -(2**63), 2**63 - 1
LAST = 2**64 - 1
TICKS = (MAX, 0, MIN, -1, 2, 1, -2, -3, 0)


def _f32(x: float) -> float:
    return float(struct.unpack(">f", struct.pack(">f", x))[0])


def _scan(docs: list[Document], query: list[float], t: int) -> list[Hit]:
    # Resolve versions independently of vector contents. A more recent release
    # can have an older revision number. A winning deletion blocks all fallback.
    latest: dict[str, int] = {}
    for i, d in enumerate(docs):
        if d.available_at is None or d.available_at > t:
            continue
        if d.id not in latest or d.revision > docs[latest[d.id]].revision:
            latest[d.id] = i
    hits = []
    for i in latest.values():
        d = docs[i]
        if d.vector is None:
            continue
        assert d.available_at is not None
        score = 0.0
        # Python's sum may compensate for rounding. Match the ordered additions
        # in the contract exactly, after rounding each operand to binary32.
        for a, b in zip(query, d.vector, strict=True):
            score += _f32(a) * _f32(b)
        hits.append(Hit(d.id, d.revision, d.available_at, i, score))
    return sorted(hits, key=lambda h: (-h.score, h.id))


@st.composite
def _collections(draw: st.DrawFn) -> tuple[list[Document], list[float]]:
    width = draw(st.integers(1, 6))
    coords = st.one_of(
        st.sampled_from([0.0, -0.0, 0.1, 1.0, -1.0, 2.0**-149, 2.0**127]),
        st.floats(allow_nan=False, allow_infinity=False, width=32),
    )
    vectors = st.lists(coords, min_size=width, max_size=width)
    identities = st.tuples(
        st.sampled_from(["A", "a", "0", "10", "é", "e\u0301", "🚀"]),
        st.sampled_from([0, 1, 2, 9, LAST]),
    )
    docs = []
    for name, revision in draw(st.lists(identities, unique=True, max_size=22)):
        at = draw(st.sampled_from([MIN, -2, -1, 0, 1, 2, MAX, None]))
        vector = draw(vectors) if draw(st.booleans()) else None
        docs.append(Document(name, revision, at, vector))
    return docs, draw(vectors)


@settings(max_examples=int(os.getenv("VECTOR_CASES", "100")), deadline=None)
@given(_collections(), st.sampled_from([0, 1, 2, 3, 6, 100]))
def test_scan_oracle(case: tuple[list[Document], list[float]], k: int) -> None:
    rows, q = case
    queries = [q, q[::-1], [-x for x in q]] * 3
    for docs in (rows, rows[::-1]):
        index = VectorIndex(iter(docs), dimension=len(q))
        expected = [_scan(docs, v, t) for v, t in zip(queries, TICKS, strict=True)]
        assert [index.count(t) for t in TICKS] == [len(hits) for hits in expected]
        wanted = [hits[:k] for hits in expected]
        assert index.search_many(map(iter, queries), iter(TICKS), k=k) == wanted
        assert [
            index.search(v, cutoff=t, k=k) for v, t in zip(queries, TICKS, strict=True)
        ] == wanted

        # Every possible release tick is probed, so this also counts all
        # versions whose live interval is nonempty, including singleton ticks.
        versions = len({h.row for hits in expected for h in hits})
        assert index.stats == {
            "dimension": len(q),
            "rows": len(docs),
            "versions": versions,
            "postings": 2 * versions,
            "unknown": sum(d.available_at is None for d in docs),
        }


def test_inclusive_boundaries_late_arrival_and_restore() -> None:
    rows = [
        Document("x", LAST, None, [100]),
        Document("x", 5, 2, [50]),
        Document("x", 7, 0, None),
        Document("x", 0, MIN, [1]),
        Document("x", 6, 0, [60]),
        Document("x", 8, MAX, [-1]),
    ]
    idx = VectorIndex(rows, dimension=1)
    assert idx.search_many([[1]] * 5, [MIN, -1, 0, MAX - 1, MAX]) == [
        [Hit("x", 0, MIN, 3, 1.0)],
        [Hit("x", 0, MIN, 3, 1.0)],
        [],
        [],
        [Hit("x", 8, MAX, 5, -1.0)],
    ]


def test_coordinate_rounding_widening_and_accumulation_order() -> None:
    rows = [
        Document("a", 0, 0, [2**60, 1, -(2**60)]),
        Document("b", 0, 0, [2**24, 1, -(2**24)]),
        Document("c", 0, 0, [1 + 2.0**-24, 0, 0]),
    ]
    idx = VectorIndex(rows, dimension=3)
    assert idx.search([1, 1, 1], cutoff=0) == [
        Hit("b", 0, 0, 1, 1.0),
        Hit("c", 0, 0, 2, 1.0),
        Hit("a", 0, 0, 0, 0.0),
    ]
    for x in [1 + 2.0**-23, 2.0**127, 2.0**-149]:
        idx = VectorIndex([Document("x", 0, 0, [x])], dimension=1)
        assert idx.search([x], cutoff=0)[0].score == x * x


def test_heap_ties_across_intervals() -> None:
    names = ["é", "🚀", "ß", "e\u0301", "a", "a\0b", "A", "2", "10"]
    rows = [Document(name, 0, i, [-0.0]) for i, name in enumerate(names)]
    for order in (rows, rows[::-1]):
        idx = VectorIndex(order, dimension=1)
        for k in range(len(rows) + 2):
            assert [h.id for h in idx.search([1], cutoff=MAX, k=k)] == sorted(names)[:k]


def test_numpy_ownership_and_concurrent_batch_reads() -> None:
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    rows = [Document(str(i), i, i, row[::-2]) for i, row in enumerate(data)]
    idx = VectorIndex(rows, dimension=2)
    data.fill(np.nan)
    rows.clear()
    queries = np.array([[1, 0], [0, -1], [0, 1]], dtype=np.float64)
    queries.flags.writeable = False

    def read(i: int) -> list[list[Hit]]:
        return idx.search_many(queries, [2, 1, 0], k=1 + i % 2)

    expected = [
        [Hit("2", 2, 2, 2, 11.0), Hit("1", 1, 1, 1, 7.0)],
        [Hit("0", 0, 0, 0, -1.0), Hit("1", 1, 1, 1, -5.0)],
        [Hit("0", 0, 0, 0, 1.0)],
    ]
    with ThreadPoolExecutor(4) as pool:
        for i, result in enumerate(pool.map(read, range(32))):
            assert result == [hits[: 1 + i % 2] for hits in expected]


@pytest.mark.parametrize("x", [float("inf"), float("-inf"), float("nan"), 1e100])
def test_finite_after_narrowing_even_if_unreachable(x: float) -> None:
    for at in [None, 0]:
        with pytest.raises(ValueError, match="non-finite"):
            VectorIndex([Document("x", 1, 0, None), Document("x", 0, at, [x])], dimension=1)
    with pytest.raises(ValueError, match="non-finite"):
        VectorIndex([], dimension=1).search([x], cutoff=0, k=0)


def test_batch_alignment_and_dimensions() -> None:
    idx = VectorIndex([], dimension=2)
    assert idx.search_many([], []) == []
    assert idx.search_many([[1, 2]], [MIN]) == [[]]
    with pytest.raises(ValueError, match="length"):
        idx.search_many([[1, 2]], [])
    with pytest.raises(ValueError, match="length"):
        idx.search_many([], [0])
    with pytest.raises(ValueError, match="dimension"):
        idx.search_many([[1, 2], [1]], [1, 2], k=0)
    with pytest.raises(ValueError, match="dimension"):
        VectorIndex([Document("x", 1, None, [])], dimension=2)
    with pytest.raises(ValueError, match="dimension"):
        VectorIndex([], dimension=0)
    with pytest.raises(ValueError, match="duplicate"):
        VectorIndex([Document("x", 0, None, None)] * 2, dimension=1)


@pytest.mark.parametrize("bad", [True, "1", 1j, np.bool_(True)])
def test_invalid_coordinate_types(bad: Any) -> None:
    with pytest.raises(TypeError):
        VectorIndex([Document("x", 1, 0, [bad])], dimension=1)
    with pytest.raises(TypeError):
        VectorIndex([], dimension=1).search([bad], cutoff=0)


def test_metadata_and_argument_ranges() -> None:
    idx = VectorIndex([], dimension=1)
    for t in [MIN - 1, MAX + 1]:
        with pytest.raises(ValueError):
            idx.count(t)
        with pytest.raises(ValueError):
            idx.search([1], cutoff=t)
        with pytest.raises(ValueError):
            VectorIndex([Document("x", 0, t, None)], dimension=1)
    for version in [-1, LAST + 1]:
        with pytest.raises(ValueError):
            VectorIndex([Document("x", version, 0, None)], dimension=1)
    with pytest.raises(ValueError):
        VectorIndex([Document("", 0, 0, None)], dimension=1)
    with pytest.raises(ValueError):
        idx.search([1], cutoff=0, k=-1)
    with pytest.raises(TypeError):
        VectorIndex([], dimension=True)
    with pytest.raises(TypeError):
        VectorIndex([Document("x", False, 0, [1])], dimension=1)
    with pytest.raises(TypeError):
        idx.search([1], cutoff=True)
    with pytest.raises(TypeError):
        idx.search([1], cutoff=0, k=False)


def test_packed_buffers_in_both_byte_orders_and_strides() -> None:
    from array import array

    for dtype in ("<f4", ">f4", "f8"):
        source = np.array([1.25, 0.5, -3], dtype=dtype)
        index = VectorIndex([Document("doc", 1, 1, source[::-1])], dimension=3)
        query = array("f", (1.25, 0.5, -3))
        source.fill(0)
        assert index.search(query, cutoff=1)[0].score == -7.25
    with pytest.raises(ValueError, match="dimensional"):
        VectorIndex([Document("doc", 1, 1, np.ones((2, 1)))], dimension=2)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_masked_coordinates_are_never_scored(
    tmp_path: Path, dtype: type[np.float32] | type[np.float64]
) -> None:
    masked = np.ma.array([1, 1000], mask=[False, True], dtype=dtype)
    docs = [Document("a", 1, 0, masked)]
    with pytest.raises(TypeError):
        VectorIndex(docs, dimension=2)
    with pytest.raises(TypeError):
        DiskIndex.build(tmp_path / "invalid", docs, dimension=2)
    assert not (tmp_path / "invalid").exists()

    valid = [Document("d", 0, 0, np.ma.array([1, 2], mask=False, dtype=dtype))]
    with DiskIndex.build(tmp_path / "valid", valid, dimension=2) as archive:
        for engine in (archive, VectorIndex(valid, dimension=2)):
            assert engine.search([1, 1], cutoff=0)[0].score == 3
            with pytest.raises(TypeError):
                engine.search(masked, cutoff=0)
            with pytest.raises(TypeError):
                replay(engine, [Query("q", 0, masked)])
