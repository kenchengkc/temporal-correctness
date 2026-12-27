"""Check Parquet projections, typed rows and archive replay without whole-file reads."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from revision_index.disk import DiskIndex
from revision_index.parquet import documents, queries
from revision_index.replay import Query, replay
from revision_index.retrieval import MAX_TICK, MIN_TICK, Document, VectorIndex

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
LAST = 2**64 - 1


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("batch_size", [1, 3, 128])
def test_polars_archive_roundtrip(tmp_path: Path, fixed: bool, batch_size: int) -> None:
    docs, qs = tmp_path / "d.parquet", tmp_path / "q.parquet"
    data = [
        Document("guide", 2, 6, [0, 2]),
        Document("guide", 0, MIN_TICK, [1, 0]),
        Document("guide", 1, 3, None),
        Document("α", LAST, 2, [0.5, 0.5]),
        Document("α", LAST - 1, MAX_TICK, None),
        Document("b", 4, None, [1, 1]),
    ]
    kind = pl.Array(pl.Float32, 2) if fixed else pl.List(pl.Float32)
    pl.DataFrame(
        {
            "revision": pl.Series([d.revision for d in data], dtype=pl.UInt64),
            "ignored": [b"x"] * len(data),
            "vector": pl.Series([d.vector for d in data], dtype=kind),
            "id": [d.id for d in data],
            "available_at": [d.available_at for d in data],
        }
    ).write_parquet(docs, row_group_size=2)
    prompts = [
        Query(str(t), t, [1, 0], text="look up", snapshot="v", relevant=["α", "guide"])
        for t in [MIN_TICK, 3, 6, MAX_TICK]
    ]
    pl.DataFrame(
        {
            "id": [q.id for q in prompts],
            "cutoff": [q.cutoff for q in prompts],
            "vector": pl.Series([q.vector for q in prompts], dtype=kind),
            "text": [q.text for q in prompts],
            "snapshot": [q.snapshot for q in prompts],
            "relevant": [q.relevant for q in prompts],
        }
    ).write_parquet(qs, row_group_size=2)
    expected = replay(VectorIndex(data, dimension=2), prompts, k=2)
    archive = tmp_path / "data.ri"
    with DiskIndex.build(
        archive, documents(docs, batch_size=batch_size), dimension=2
    ) as disk:
        disk.verify()
        assert disk.stats["unknown"] == 1
        assert disk.count(3) == 1  # Deleted guide.
        assert disk.count(6) == 2  # Restored guide.
        assert disk.count(MAX_TICK) == 2  # Delayed older deletion of α loses.
    with DiskIndex(archive) as disk:
        assert replay(disk, queries(str(qs), batch_size=batch_size), k=2) == expected


def test_projection_and_owned_view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "q.parquet"
    pq.write_table(
        pa.table(
            {
                "extra": [b"x"] * 5,
                "vector": pa.array([[i, 0] for i in range(5)], type=pa.list_(pa.float32())),
                "cutoff": pa.array(range(5), type=pa.uint32()),
                "id": list("abcde"),
            }
        ),
        path,
    )
    method = pq.ParquetFile.iter_batches
    sizes = []

    def observe(reader: Any, **kwargs: Any) -> Iterator[Any]:
        assert kwargs["use_threads"] is False
        assert kwargs["batch_size"] == 2
        assert set(kwargs["columns"]) == {"id", "cutoff", "vector"}
        for batch in method(reader, **kwargs):
            sizes.append(batch.num_rows)
            yield batch

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", observe)
    stream = queries(path, batch_size=2)
    assert sizes == []
    first = next(stream)
    assert sizes == [2]
    assert first.text == first.snapshot == "" and first.relevant == ()
    assert [q.id for q in stream] == list("bcde")
    assert sizes == [2, 2, 1]
    path.unlink()
    assert isinstance(first.vector, np.ndarray)
    assert first.vector.dtype == np.float32
    assert not first.vector.flags.writeable and not first.vector.flags.owndata
    np.testing.assert_array_equal(first.vector, [0, 0])


def _query(path: Path, **fields: Any) -> None:
    base = {"id": ["q"], "cutoff": [0], "vector": [[1.0]]}
    pq.write_table(pa.table({**base, **fields}), path)


def test_archive_and_replay_commands(tmp_path: Path) -> None:
    docs, qs = tmp_path / "documents.parquet", tmp_path / "queries.parquet"
    archive = tmp_path / "docs.ri"
    pq.write_table(
        pa.table(
            {
                "id": ["a", "a"],
                "revision": [1, 2],
                "available_at": [0, 2],
                "vector": [[1.0, 0.0], [0.0, 1.0]],
            }
        ),
        docs,
    )
    _query(qs, vector=[[1.0, 0.0]], relevant=[["a"]])

    def run(command: str, *args: str | Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", f"revision_index.{command}_cli", *args],
            text=True,
            capture_output=True,
            timeout=30,
        )

    built = run("archive", "build", docs, archive, "--dimension", "2", "--parquet")
    assert built.returncode == 0, built.stderr
    assert json.loads(built.stdout)["fingerprint"]
    replayed = run("replay", archive, qs, "--archive", "--parquet", "-k", "1")
    assert replayed.returncode == 0, replayed.stderr
    result = json.loads(replayed.stdout)
    assert result["queries"] == result["as_of_target_hits"] == result["latest_invalid"] == 1
    assert result["filtered_hits"] == 0
    direct = run("replay", docs, qs, "--parquet", "-k", "1")
    assert direct.returncode == 0, direct.stderr
    assert json.loads(direct.stdout) == result

    _query(qs, cutoff=[True])
    invalid = run("replay", archive, qs, "--archive", "--parquet")
    assert invalid.returncode == 2
    assert str(qs) in invalid.stderr and "expected integer" in invalid.stderr
    assert "Traceback" not in invalid.stderr


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_float_conversion_and_large_lists(tmp_path: Path, dtype: str) -> None:
    path = tmp_path / "values.parquet"
    values = np.asarray([0.125, 0.3], dtype=dtype)
    _query(path, vector=pa.array([values], type=pa.large_list(getattr(pa, dtype)())))
    result = next(queries(path))
    assert isinstance(result.vector, np.ndarray) and result.vector.dtype == np.float32
    np.testing.assert_array_equal(result.vector, values.astype(np.float32))


@pytest.mark.parametrize(
    ("field", "value", "why"),
    [
        ("id", [7], "string"),
        ("id", [""], "query id"),
        ("cutoff", [True], "integer"),
        ("cutoff", [1.0], "integer"),
        ("cutoff", pa.array([MAX_TICK + 1], type=pa.uint64()), "timestamp"),
        ("cutoff", pa.array([0], type=pa.timestamp("ns")), "integer"),
        ("cutoff", pa.array([None], type=pa.int64()), "timestamp"),
        ("vector", [1.0], "list of floats"),
        ("vector", [[1, 0]], "list of floats"),
        ("vector", pa.array([None], type=pa.list_(pa.float32())), "null query"),
        ("vector", pa.array([[]], type=pa.list_(pa.float32())), "empty vector"),
        ("vector", [[1.0, None]], "null coordinate"),
        ("vector", [[float("nan")]], "non-finite"),
        ("vector", [[float("-inf")]], "non-finite"),
        ("vector", [[1e100]], "non-finite"),
        ("text", pa.array([None], type=pa.string()), "strings"),
        ("snapshot", [3], "string"),
        ("relevant", [["A", "A"]], "duplicate"),
        ("relevant", [["A", None]], "document id"),
        ("relevant", [[True]], "list of strings"),
    ],
)
def test_reject_invalid_query(tmp_path: Path, field: str, value: Any, why: str) -> None:
    path = tmp_path / "bad.parquet"
    _query(path, **{field: value})
    with pytest.raises(ValueError, match=f"bad.parquet.*{why}"):
        list(queries(path))


@pytest.mark.parametrize(
    ("field", "value", "why"),
    [
        ("available_at", [False], "integer"),
        ("available_at", [0.0], "integer"),
        ("revision", [-1], "revision"),
        ("revision", [True], "integer"),
        ("revision", [1.0], "integer"),
        ("revision", pa.array([None], type=pa.uint64()), "revision"),
        ("id", pa.array([None], type=pa.large_string()), "document id"),
        ("vector", [[0.0, None]], "null coordinate"),
    ],
)
def test_validate_even_unknown_versions(
    tmp_path: Path, field: str, value: Any, why: str
) -> None:
    path = tmp_path / "bad.parquet"
    data = {"revision": [0], "available_at": pa.array([None], type=pa.int64()), field: value}
    _query(path, **data)
    with pytest.raises(ValueError, match=why):
        list(documents(path))


def test_validate_before_first_batch_and_after_a_prefix(tmp_path: Path) -> None:
    path = tmp_path / "bad.parquet"
    empty = pa.table(
        {
            "id": pa.array([], type=pa.string()),
            "vector": pa.array([], type=pa.list_(pa.float32())),
        }
    )
    pq.write_table(empty, path)
    with pytest.raises(ValueError, match="missing.*cutoff"):
        list(queries(path))
    pq.write_table(empty.append_column("id", empty["id"]), path)
    with pytest.raises(ValueError, match="duplicate.*id"):
        list(queries(path))
    pq.write_table(empty.append_column("cutoff", pa.array([], type=pa.int64())), path)
    assert list(queries(path)) == []

    pq.write_table(
        pa.table(
            {
                "id": ["a", "b"],
                "revision": [0, 0],
                "available_at": [1, 2],
                "vector": [[0.0], [1.0, 2.0]],
            }
        ),
        path,
        row_group_size=1,
    )
    stream = documents(path, batch_size=1)
    assert next(stream).id == "a"
    with pytest.raises(ValueError, match="row 1.*width"):
        next(stream)
    archive = tmp_path / "not-published.ri"
    with pytest.raises(ValueError, match="width"):
        DiskIndex.build(archive, documents(path, batch_size=1), dimension=1)
    assert not archive.exists()


def test_optional_dependencies_and_bad_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "broken.parquet"
    path.write_bytes(b"missing footer")
    with pytest.raises(ValueError, match="broken.parquet"):
        list(documents(path))
    with pytest.raises(ValueError, match="batch_size"):
        list(documents(path, batch_size=0))
    with pytest.raises(TypeError, match="batch_size"):
        list(documents(path, batch_size=True))
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(ValueError, match="parquet extra"):
        list(queries(path))
