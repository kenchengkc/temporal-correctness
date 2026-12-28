"""Check version boundaries with tiny local snapshots and no model weights."""

import json
import sys
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from examples import versionqa
from examples.minilm import DocumentText
from examples.versionqa import _documents, _questions, _schedule


def test_replacement_and_shrinking_documents(tmp_path: Path) -> None:
    path = tmp_path / "history.parquet"
    table = pa.table(
        {
            "document": ["m", "n", "m", "m", "m", "m"],
            "chunk_index": [1, 0, 0, 0, 1, 0],
            "version_raw": [
                "2020-03-01",
                "2020-02-28",
                "2020-02-29",
                "2020-02-28",
                "2020-02-28",
                "2020-03-01",
            ],
            "text": ["back", "keep", "same", "same", "gone", "same"],
        }
    )
    t = date(2020, 2, 28).toordinal()
    pq.write_table(table, path)
    assert _documents(path) == [
        DocumentText("m#0", 20200228, t, "same"),
        DocumentText("m#1", 20200228, t, "gone"),
        DocumentText("n#0", 20200228, t, "keep"),
        DocumentText("m#0", 20200229, t + 1, "same"),
        DocumentText("m#1", 20200229, t + 1, None),
        DocumentText("m#0", 20200301, t + 2, "same"),
        DocumentText("m#1", 20200301, t + 2, "back"),
    ]
    pq.write_table(table.slice(0, 1), path)
    with pytest.raises(ValueError, match="incomplete"):
        _documents(path)
    pq.write_table(pa.concat_tables([table, table]), path)
    with pytest.raises(ValueError, match="duplicate"):
        _documents(path)


def test_cache_only_uses_embeddings_ready_by_the_snapshot() -> None:
    docs = [
        DocumentText("a", 1, 0, "same"),
        DocumentText("b", 1, 0, "same"),
        DocumentText("a", 2, 1, None),
        DocumentText("c", 2, 1, "same"),
        DocumentText("a", 3, 5, "same"),
        DocumentText("b", 3, 5, "changed"),
    ]
    assert [r["ready_at"] for r in _schedule(docs, reuse=False)] == [1, 1, 2, 6, 6]
    assert [r["ready_at"] for r in _schedule(docs, reuse=True)] == [1, 1, 1, 5, 6]


def test_one_embedding_per_text_preserves_revision_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = [
        DocumentText("a", 1, 0, "long text"),
        DocumentText("b", 1, 0, "B"),
        DocumentText("a", 2, 1, "long text"),
        DocumentText("b", 2, 1, None),
    ]
    output = tmp_path / "run"

    def encode(texts: list[str], cache: Path) -> Iterator[list[float]]:
        assert texts == ["B", "long text"]
        yield [1.0]
        yield [2.0]

    monkeypatch.setattr(versionqa, "encode", encode)
    monkeypatch.setattr(versionqa, "_fetch", lambda *_: tmp_path)
    monkeypatch.setattr(versionqa, "_documents", lambda _: docs)
    monkeypatch.setattr(versionqa, "_questions", lambda _: [("q", "B", date(2020, 2, 29))])
    monkeypatch.setattr(sys, "argv", ["versionqa", str(output)])
    versionqa.main()
    with (output / "documents.jsonl").open() as f:
        rows = list(map(json.loads, f))
    assert [r["vector"] for r in rows] == [[2], [1], [2], None]
    assert [(r["id"], r["revision"]) for r in rows] == [(d.id, d.revision) for d in docs]
    assert json.loads((output / "queries.jsonl").read_text())["vector"] == [1]
    for filename, reuse in (("ready", False), ("cached", True)):
        with (output / f"{filename}.jsonl").open() as f:
            assert list(map(json.loads, f)) == list(_schedule(docs, reuse=reuse))


def test_only_use_explicit_question_dates(tmp_path: Path) -> None:
    path = tmp_path / "queries.csv"
    category = "Version-Specific Content Retrieval"
    path.write_text(
        "type,question,answer\n"
        "Other,Skip this,2025-01-01\n"
        f"{category},First on 1 May 2019?,2018-01-01\n"
        f"{category},Second on 2024-02-29?,2024-03-01\n",
        encoding="utf-8",
    )
    first, second = _questions(path)
    assert first[2] == date(2019, 5, 1)
    assert second[2] == date(2024, 2, 29)
    assert first[0] != second[0]
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{category},Compare 2020-01-01 to 2021-01-01?,Unknown\n")
    with pytest.raises(ValueError):
        _questions(path)
