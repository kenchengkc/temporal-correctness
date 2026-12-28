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
from revision_index.replay import (
    Query,
    Readiness,
    Reference,
    iter_replay,
    replay,
    summarize,
    summarize_results,
)
from revision_index.retrieval import Document, VectorIndex

FIXTURES = Path(__file__).resolve().parents[2] / "examples/retrieval"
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


def test_both_commands_report_duplicate_keys_with_source_line(tmp_path: Path) -> None:
    invalid, target = tmp_path / "docs.jsonl", tmp_path / "output"
    invalid.write_text(DOCS.read_text().splitlines()[0] + '\n{"id":"a","id":"b"}\n')
    for result in (
        _run("archive", "build", invalid, target, "--dimension", "2"),
        _run("replay", invalid, QS, "--jsonl", target),
    ):
        assert result.returncode == 2
        assert f"{invalid}:2: duplicate JSON key" in result.stderr
        assert not target.exists()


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


def test_wrong_database_encoding_changes_tie_order(tmp_path: Path) -> None:
    # UTF-16LE would sort "Ā" before "B". Re-encode an otherwise valid file.
    src, dest = tmp_path / "src", tmp_path / "utf16"
    docs = [Document("B", 1, 0, [1]), Document("Ā", 1, 0, [1])]
    with DiskIndex.build(src, docs, dimension=1) as archive:
        assert archive.search([1], cutoff=0, k=1)[0].id == "B"
    with closing(sqlite3.connect(src)) as original, closing(sqlite3.connect(dest)) as db:
        db.execute("PRAGMA encoding='UTF-16le'")
        db.executescript("\n".join(original.iterdump()))
        db.execute("PRAGMA application_id=0x52495658")
        db.execute("PRAGMA user_version=1")
    with pytest.raises(ArchiveError, match="encoding"):
        DiskIndex(dest)


def test_wrong_text_collation_does_not_alias_ids(tmp_path: Path) -> None:
    # Some SQLite writers use case-insensitive text columns by default.
    src, dest = tmp_path / "src", tmp_path / "nocase"
    with DiskIndex.build(src, [Document("d", 1, 0, [1])], dimension=1):
        pass
    with closing(sqlite3.connect(src)) as original, closing(sqlite3.connect(dest)) as db:
        sql = "\n".join(original.iterdump())
        db.executescript(sql.replace("key TEXT", "key TEXT COLLATE NOCASE"))
        db.execute("PRAGMA application_id=0x52495658")
        db.execute("PRAGMA user_version=1")
    with DiskIndex(dest) as reader:
        reader.verify()
        report = replay(reader, [Query("q", 0, [1], relevant=["D"])])
        assert report["queries"][0]["eligible"] == []


def test_verify_rechecks_vector_values_even_with_consistent_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bad"
    with monkeypatch.context() as fake_writer:
        fake_writer.setattr("revision_index.disk.finite_vector", lambda x: True)
        with DiskIndex.build(path, [Document("a", 0, None, [float("inf")])], dimension=1):
            pass
    with DiskIndex(path) as db, pytest.raises(ArchiveError):
        db.verify()


def test_verify_rejects_real_rank_even_if_it_compares_equal(tmp_path: Path) -> None:
    path = tmp_path / "malformed"
    with DiskIndex.build(path, [Document("a", 0, 1, [1])], dimension=1):
        pass
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            ALTER TABLE windows RENAME TO old;
            CREATE TABLE windows AS SELECT pos, CAST(rank AS REAL) AS rank,
                first, last, deleted, key FROM old;
            DROP TABLE old;
        """)
    with DiskIndex(path) as db, pytest.raises(ArchiveError):
        db.verify()


@pytest.mark.parametrize(
    "sql",
    [
        # The records join coerces '0' to an integer. The windows join
        # has no numeric affinity and would silently skip this vector.
        """
        ALTER TABLE payload RENAME TO p;
        CREATE TABLE payload AS SELECT '0' AS pos, vec FROM p;
        ALTER TABLE windows RENAME TO w;
        CREATE TABLE windows AS SELECT +pos AS pos, rank, first, last, deleted, key FROM w;
        """,
        """
        ALTER TABLE records RENAME TO r;
        CREATE TABLE records AS SELECT CAST(pos AS REAL) AS pos, key, rev, at, deleted FROM r;
        """,
        """
        ALTER TABLE records RENAME TO r;
        CREATE TABLE records AS SELECT pos, key, rev, at, CAST(deleted AS REAL) AS deleted FROM r;
        """,
    ],
    ids=["text-payload-position", "real-record-position", "real-deletion-flag"],
)
def test_verify_rejects_coerced_record_fields(tmp_path: Path, sql: str) -> None:
    path = tmp_path / "malformed"
    with DiskIndex.build(path, [Document("a", 0, 1, [1])], dimension=1):
        pass
    with closing(sqlite3.connect(path)) as db:
        db.executescript(sql)
    with DiskIndex(path) as db, pytest.raises(ArchiveError):
        db.verify()


def test_duplicate_searchable_hit_across_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without full verification a duplicate window can cross block boundaries.
    # The published top two stay distinct, but one observed hit could earn 2/2.
    monkeypatch.setattr("revision_index.disk._BLOCK_BYTES", 4)
    path = tmp_path / "malformed"
    docs = [
        Document("pending", 1, 0, [3]),
        Document("runner-up", 1, 0, [1]),
        Document("best", 1, 0, [2]),
    ]
    with DiskIndex.build(path, docs, dimension=1):
        pass
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            ALTER TABLE windows RENAME TO old;
            CREATE TABLE windows AS SELECT * FROM old;
            INSERT INTO windows SELECT * FROM old WHERE pos=2;
            DROP TABLE old;
        """)
    ready = [Readiness(d.id, 1, None if d.id == "pending" else 0) for d in docs]
    observed = {"q": [Reference("best", 1)]}
    with DiskIndex(path) as index, pytest.raises(ArchiveError, match="retrieval invariant"):
        replay(index, [Query("q", 0, [1])], k=2, readiness=ready, observed=observed)
