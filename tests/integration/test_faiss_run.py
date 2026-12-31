"""Compare the example CLI with single-threaded Faiss on a fixed snapshot."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from examples.minilm import write_jsonl

faiss = pytest.importorskip("faiss")


@pytest.mark.parametrize(
    "flags, links, probes",
    [
        ([], None, None),
        (["--ef-search", "5"], 16, None),
        (["--ef-search", "10", "--links", "8"], 8, None),
        (["--nprobe", "4"], None, 4),
    ],
)
def test_record_index(
    flags: list[str],
    links: int | None,
    probes: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from examples.sklearn_history.faiss_run import _read, main

    rng = np.random.default_rng(42)
    data = rng.normal(size=(400, 16)).astype(np.float32)
    queries = rng.normal(size=(4, 16)).astype(np.float32)
    write_jsonl(
        tmp_path / "documents.jsonl",
        (
            {"id": f"d{i:03}", "revision": 7, "available_at": 1, "vector": row.tolist()}
            for i, row in reversed(list(enumerate(data)))
        ),
    )
    write_jsonl(
        tmp_path / "queries.jsonl",
        (
            {"id": f"q{i}", "cutoff": int(i != 1), "vector": row.tolist()}
            for i, row in enumerate(queries)
        ),
    )
    output = tmp_path / "run.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "faiss_run",
            str(tmp_path),
            "--mode",
            "historical",
            "--out",
            str(output),
            "--index-sizes",
            *flags,
        ],
    )
    main()
    index = faiss.IndexFlatIP(16)
    if links is not None:
        index = faiss.IndexHNSWFlat(16, links, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 80
        index.hnsw.efSearch = int(flags[1])
    if probes is not None:
        index = faiss.IndexIVFFlat(index, 16, 8, faiss.METRIC_INNER_PRODUCT)
        index.train(data)
        index.nprobe = probes
    index.add(data)
    _, labels = index.search(queries, 5)
    assert _read(output) == [
        {
            "id": f"q{i}",
            "hits": [] if i == 1 else [{"id": f"d{j:03}", "revision": 7} for j in hits],
        }
        for i, hits in enumerate(labels)
    ]
    size = faiss.serialize_index(index).nbytes
    assert json.loads(capsys.readouterr().out) == {
        "serialized_bytes": size,
        "snapshots": [
            {"cutoff": 1, "vectors": 400, "queries": 3, "bytes": size},
            {"cutoff": 0, "vectors": 0, "queries": 1, "bytes": 0},
        ],
    }


def test_ivf_short_result_does_not_alias_last_document() -> None:
    from examples.sklearn_history.faiss_run import trace

    vectors = np.eye(8).tolist()
    docs = [
        {"id": str(i), "revision": 1, "available_at": 0, "vector": v}
        for i, v in enumerate(vectors)
    ]
    queries = [{"id": "q", "cutoff": 0, "vector": vectors[0]}]
    assert trace(docs, queries, historical=True, nprobe=1) == [
        {"id": "q", "hits": [{"id": "0", "revision": 1}]}
    ]
    with pytest.raises(ValueError, match="at least 8"):
        trace(docs[:-1], queries, historical=True, nprobe=1)


@pytest.mark.parametrize(
    "ef_search, links, nprobe",
    [(5, None, 4), (None, 8, None), (5, 1, None), (None, None, 9), (None, None, 0)],
)
def test_invalid_index_settings(
    ef_search: int | None, links: int | None, nprobe: int | None
) -> None:
    from examples.sklearn_history.faiss_run import trace

    with pytest.raises(ValueError, match="nprobe|links"):
        trace([], [], historical=True, ef_search=ef_search, links=links, nprobe=nprobe)
