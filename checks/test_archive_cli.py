"""Archive lifecycle, storage failures, query streaming and CLI compatibility."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from revision_index.disk import ArchiveError, DiskIndex
from revision_index.replay import Query, iter_replay, replay, summarize, summarize_results
from revision_index.retrieval import Document, VectorIndex

FIXTURES = Path(__file__).resolve().parents[1] / "examples/retrieval"
DOCS = FIXTURES / "documents.jsonl"
QS = FIXTURES / "queries.jsonl"
TRACE = FIXTURES / "run.jsonl"


def _run(module: str, *args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", f"revision_index.{module}_cli", *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _build(path: Path) -> str:
    result = _run("archive", "build", DOCS, path, "--dimension", "2")
    assert result.returncode == 0, result.stderr
    info = json.loads(result.stdout)
    assert info["rows"] == 5 and info["versions"] == 4
    assert len(info["fingerprint"]) == 64
    return str(info["fingerprint"])


def test_archive_replay_identical_to_original(tmp_path: Path) -> None:
    db = tmp_path / "q #1?.ri"
    fingerprint = _build(db)
    for command in ("info", "verify"):
        r = _run("archive", command, db)
        assert r.returncode == 0 and json.loads(r.stdout)["fingerprint"] == fingerprint
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    args = [str(QS), "-k", "2", "--run", str(TRACE), "--min-recall", "1"]
    memory = _run("replay", DOCS, *args, "--out", old)
    disk = _run(
        "replay", db, *args, "--out", new, "--archive", "--verify", "--batch-size", "2"
    )
    assert disk.returncode == memory.returncode == 0, disk.stderr
    assert memory.stdout == disk.stdout and old.read_bytes() == new.read_bytes()
    # Trace order can differ from query order, even across batch boundaries.
    run = tmp_path / "reversed"
    run.write_text("\n".join(TRACE.read_text().splitlines()[::-1]))
    rows = tmp_path / "rows.jsonl"
    streamed = _run(
        "replay",
        db,
        QS,
        "--archive",
        "--batch-size",
        "1",
        "--jsonl",
        rows,
        "-k",
        "2",
        "--run",
        run,
        "--min-recall",
        "1",
    )
    assert streamed.returncode == 0, streamed.stderr
    assert streamed.stdout == memory.stdout
    assert [json.loads(x) for x in rows.read_text().splitlines()] == json.loads(
        old.read_bytes()
    )["queries"]


def test_invalid_input_never_publishes_file(tmp_path: Path) -> None:
    target = tmp_path / "target"
    broken = tmp_path / "broken"
    broken.write_text(QS.read_text() + QS.read_text().splitlines()[0])
    for content in [DOCS.read_text() + '{"id":', DOCS.read_text() * 2]:
        invalid = tmp_path / "invalid"
        invalid.write_text(content)
        result = _run("archive", "build", invalid, target, "--dimension", "2")
        assert result.returncode == 2 and "Traceback" not in result.stderr
        assert not target.exists()
    failures: list[list[str | Path]] = [
        [DOCS, broken, "--batch-size", "1"],
        [DOCS, QS, "--batch-size", "0"],
        [DOCS, QS, "--out", tmp_path / "out.json"],
        [DOCS, QS, "--verify"],
    ]
    for args in failures:
        result = _run("replay", *args, "--jsonl", target)
        assert result.returncode == 2 and not target.exists()
    assert not list(tmp_path.glob(".revision-*"))


def test_empty_archives_and_unverifiable_trace(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.touch()
    db = tmp_path / "db"
    assert _run("archive", "build", empty, db, "--dimension", "2").returncode == 0
    result = _run(
        "replay",
        db,
        QS,
        "--archive",
        "--run",
        TRACE,
        "--min-recall",
        "1",
        "--jsonl",
        tmp_path / "r",
    )
    assert result.returncode == 2 and not (tmp_path / "r").exists()
    result = _run("replay", db, QS, "--archive", "--run", TRACE, "--jsonl", tmp_path / "r")
    assert result.returncode == 1 and json.loads(result.stdout)["observed_unknown"] == 6
    assert len((tmp_path / "r").read_text().splitlines()) == 3


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE windows SET first=first-1 WHERE pos=1",
        "UPDATE windows SET rank=5 WHERE pos=0",
        "DELETE FROM windows WHERE pos=1",
        "UPDATE records SET key='changed' WHERE pos=2",
        "UPDATE payload SET vec=zeroblob(8) WHERE pos=0",
        "DELETE FROM payload WHERE pos=0",
        "INSERT INTO payload VALUES (50,zeroblob(8))",
        "UPDATE manifest SET rows=999",
    ],
)
def test_verification_detects_internally_valid_sqlite_edits(tmp_path: Path, sql: str) -> None:
    path = tmp_path / "corrupt.ri"
    with DiskIndex.build(
        path,
        (Document(**json.loads(line)) for line in DOCS.read_text().splitlines()),
        dimension=2,
    ) as db:
        db.verify()
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(sql)
        connection.commit()
    with DiskIndex(path) as db, pytest.raises(ArchiveError):
        db.verify()


def test_streaming_equivalence_and_query_dedup(tmp_path: Path) -> None:
    docs = [Document(**json.loads(line)) for line in DOCS.read_text().splitlines()]
    queries = [Query(**json.loads(line)) for line in QS.read_text().splitlines()]
    report = replay(VectorIndex(docs, dimension=2), queries, k=2)
    consumed = []

    def source() -> Iterator[Query]:
        for q in queries:
            consumed.append(q.id)
            yield q

    with DiskIndex.build(tmp_path / "d", docs, dimension=2) as db:
        rows = iter_replay(db, source(), k=2, batch_size=2)
        first = next(rows)
        assert consumed == ["q1", "q2"]
        assert [first, *rows] == report["queries"]
        counts = summarize_results(iter_replay(db, queries, k=2, batch_size=1))
        assert counts == summarize(report)
        with pytest.raises(ValueError, match="duplicate query"):
            list(iter_replay(db, [*queries, queries[0]], batch_size=1))
    with pytest.raises(ValueError, match="closed"):
        db.search([0, 1], cutoff=2)


@pytest.mark.parametrize("bad", [[float("nan")], [float("inf")], [1e100], [], [True]])
def test_invalid_even_when_unavailable(tmp_path: Path, bad: Any) -> None:
    with pytest.raises((ValueError, TypeError)):
        DiskIndex.build(tmp_path / "bad", [Document("a", 0, None, bad)], dimension=1)
    assert not list(tmp_path.iterdir())


def test_malformed_labels_fail_in_all_modes(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    labels.write_text('{"1": 1}')
    for options in (
        [],
        ["--out", str(tmp_path / "report")],
        ["--jsonl", str(tmp_path / "r")],
    ):
        r = _run("replay", DOCS, QS, "--versions", labels, *options)
        assert r.returncode == 2 and "version labels" in r.stderr
        r = _run("replay", DOCS, QS, "--title", "", *options)
        assert r.returncode == 2 and "title" in r.stderr
    assert list(tmp_path.iterdir()) == [labels]


def test_spill_sort_and_direct_build_are_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import revision_index.disk as disk

    docs = [Document(**json.loads(line)) for line in DOCS.read_text().splitlines()]
    queries = [Query(**json.loads(line)) for line in QS.read_text().splitlines()]
    with DiskIndex.build(tmp_path / "d", docs, dimension=2) as mem:
        fingerprint = mem.fingerprint
        expected = replay(mem, queries)
    monkeypatch.setattr(disk, "_SORT_AT", 1)
    with DiskIndex.build(tmp_path / "s", docs, dimension=2) as staged:
        staged.verify()
        assert fingerprint == staged.fingerprint
        assert replay(staged, queries) == expected
    with pytest.raises(ValueError, match="duplicate"):
        DiskIndex.build(tmp_path / "invalid", [*docs, docs[0]], dimension=2)
    assert not (tmp_path / "invalid").exists()


def test_expected_fingerprint_and_invalid_manifest(tmp_path: Path) -> None:
    path = tmp_path / "test.ri"
    fingerprint = _build(path)
    assert _run("archive", "verify", path, "--expect", fingerprint).returncode == 0
    assert _run("archive", "verify", path, "--expect", "0" * 64).returncode == 2
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA user_version=999")
    with pytest.raises(ArchiveError, match="version"):
        DiskIndex(path)
