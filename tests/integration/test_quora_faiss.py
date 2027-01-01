"""Check live candidate reconstruction against the prepared corpus."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from examples.quora.data import DIMENSION
from examples.quora.live import _find
from examples.quora.rerank import density
from examples.quora.search import load_index, search

faiss = pytest.importorskip("faiss")


@pytest.mark.parametrize("probes", [0, 2])
def test_index_candidates_match_corpus_in_search_order(tmp_path: Path, probes: int) -> None:
    faiss.omp_set_num_threads(1)
    matrix = np.random.default_rng(12).standard_normal((128, DIMENSION), dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix[63] = matrix[64]  # Keep a tie and a short forum with fewer than 50 hits.
    np.save(tmp_path / "corpus.npy", matrix)
    bounds = None if probes else (50, 80)
    if probes:
        ivf = faiss.IndexIVFFlat(
            faiss.IndexFlatIP(DIMENSION), DIMENSION, probes, faiss.METRIC_INNER_PRODUCT
        )
        ivf.train(matrix)
        ivf.add(matrix)
        faiss.write_index(ivf, str(tmp_path / "ivf.faiss"))

    query = matrix[63].tolist()
    expected = search(load_index(tmp_path, probes, bounds), query)
    offset = bounds[0] if bounds else 0
    global_pool = [(offset + i, score) for i, score in expected]
    original = matrix[[i for i, _ in global_pool]]
    assert len(expected) == (50 if probes else 30)
    assert _find(tmp_path, probes, query, bounds, False) == (global_pool, [])
    assert _find(tmp_path, probes, query, bounds, True) == (global_pool, density(original))


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX memory APIs")
def test_lookup_compares_local_ids_to_independent_global_rows(tmp_path: Path) -> None:
    from examples.quora.lookup import compare

    matrix = np.eye(DIMENSION, dtype=np.float32)
    np.save(tmp_path / "corpus.npy", matrix)
    reference = tmp_path / "copy.npy"
    np.save(reference, matrix)
    roster = tmp_path / "queries.jsonl"
    queries = [{"id": f"tex:{i}", "vector": matrix[i].tolist()} for i in (7, 9)]
    roster.write_text("".join(json.dumps(row) + "\n" for row in queries))
    forums = {"tex": (6, 18)}
    result = compare(tmp_path, roster, reference, forums)
    assert result["queries"] == 2
    assert result.keys() == {"queries", "major_faults", "lookup_and_density_ns"}

    # Same pairwise cosines, wrong vectors. Checking just the scores would miss this.
    np.save(reference, -matrix)
    with pytest.raises(ValueError, match="vectors or density differ"):
        compare(tmp_path, roster, reference, forums)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX memory APIs")
def test_lock_covers_the_ivf_payload_and_direct_map(monkeypatch: pytest.MonkeyPatch) -> None:
    from examples.quora import resident

    buffers: list[tuple[int, int]] = []
    monkeypatch.setattr(resident, "_lock", lambda ptr, size: buffers.append((ptr, size)))
    faiss.omp_set_num_threads(1)
    index = faiss.IndexIVFFlat(faiss.IndexFlatIP(3), 3, 2, faiss.METRIC_INNER_PRODUCT)
    data = np.random.default_rng(7).random((100, 3), dtype=np.float32)
    index.train(data)
    index.add(data)
    index.make_direct_map()
    resident.lock_buffers(index)
    # Centroids, direct map, and each list's native vector and 64-bit ID arrays.
    lists = index.invlists
    expected = [
        (int(faiss.downcast_index(index.quantizer).get_xb()), 2 * 3 * 4),
        (int(index.direct_map.array.data()), 100 * 8),
    ]
    for i in range(2):
        n = lists.list_size(i)
        expected.extend(
            [(int(lists.get_codes(i)), n * 3 * 4), (int(lists.get_ids(i)), n * 8)]
        )
    assert buffers == expected


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX memory APIs")
def test_denied_lock_fails_warmup_without_caching_the_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ctypes
    import errno
    import mmap

    from examples.quora import resident

    calls = []

    def denied(start: ctypes.c_void_p, length: ctypes.c_size_t) -> int:
        calls.append((start.value, length.value))
        ctypes.set_errno(errno.ENOMEM)
        return -1

    monkeypatch.setattr(resident, "_mlock", denied)
    matrix = np.eye(4, DIMENSION, dtype=np.float32)
    np.save(tmp_path / "corpus.npy", matrix)
    for _ in range(2):
        with pytest.raises(OSError, match="lock Faiss") as exc:
            _find(tmp_path, 0, matrix[0].tolist(), None, False, True)
        assert exc.value.errno == errno.ENOMEM
    assert len(calls) == 2
    for address, size in calls:
        assert address and address % mmap.PAGESIZE == 0
        assert matrix.nbytes <= size < matrix.nbytes + mmap.PAGESIZE
    _find(tmp_path, 0, matrix[0].tolist(), None, False)
