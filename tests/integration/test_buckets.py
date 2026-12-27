"""Integration checks for chronological replay summaries and per-bucket recall."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from revision_index.disk import DiskIndex
from revision_index.replay import (
    Evidence,
    Query,
    Reference,
    Result,
    replay,
    summarize,
    summarize_results,
)
from revision_index.retrieval import Document, VectorIndex

MIN, MAX = -(2**63), 2**63 - 1
FIXTURES = Path(__file__).resolve().parents[2] / "examples/retrieval"
DOCS, QS, TRACE = (
    FIXTURES / name for name in ("documents.jsonl", "queries.jsonl", "run.jsonl")
)


def _run(expected: int, *args: str | Path) -> str:
    result = subprocess.run(
        [sys.executable, "-m", "revision_index.replay_cli", *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == expected, (args, result.stdout, result.stderr)
    assert "Traceback" not in result.stderr
    return result.stdout


def _write(path: Path, rows: Iterable[object]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _statuses(hits: Iterable[Evidence]) -> dict[str, int]:
    counts = Counter(hit["status"] for hit in hits)
    return {s: counts[s] for s in ("visible", "future", "superseded", "deleted", "unknown")}


def test_shuffled_cutoffs_signed_boundaries_and_statuses(tmp_path: Path) -> None:
    archive, queries, trace, output = (tmp_path / p for p in ("a", "q", "t", "by-time"))
    docs = [
        Document("edited", 2, 0, [2]),
        Document("edited", 1, MIN, [5]),
        Document("edited", 3, None, [99]),
        Document("restored", 1, MIN, [4]),
        Document("restored", 2, -10, None),
        Document("restored", 3, 10, [3]),
        Document("new", 1, MAX, [6]),
    ]
    with DiskIndex.build(archive, docs, dimension=1):
        pass
    ticks = [MAX, -1, MIN + 8, 0, MAX - 8, -10, MIN, 10, MAX - 7, -11, 9, MIN + 7]
    # Snapshot labels are deliberately identical across all cutoffs.
    questions = [
        Query(str(t), t, [1], snapshot="all", relevant=["restored", "new"]) for t in ticks
    ]
    refs = [Reference("edited", r) for r in (1, 2, 3)] + [Reference("restored", 1)]
    run = {q.id: refs for q in reversed(questions)}
    _write(queries, map(asdict, questions))
    _write(trace, ({"id": key, "hits": list(map(asdict, hits))} for key, hits in run.items()))
    args = (archive, queries, "--archive", "--run", trace, "--batch-size", "2")
    stdout = _run(1, *args, "--by-time", output, "--bucket-ticks", "10")
    report = replay(VectorIndex(docs, dimension=1), questions, observed=run)
    assert json.loads(stdout) == summarize(report)

    # The two intervals clipped by signed limits each contain eight ticks.
    bounds = [
        (MIN, MIN + 7),
        (MIN + 8, MIN + 17),
        (-20, -11),
        (-10, -1),
        (0, 9),
        (10, 19),
        (MAX - 17, MAX - 8),
        (MAX - 7, MAX),
    ]
    for row, (first, last) in zip(_read(output), bounds, strict=True):
        group = [q for q in report["queries"] if first <= int(q["cutoff"]) <= last]
        assert row == {
            "first": str(first),
            "last": str(last),
            "counts": summarize_results(group),
            "latest_status": _statuses(h for q in group for h in q["latest"]),
            "observed_status": _statuses(h for q in group for h in q["observed"]),
        }


def test_rare_valid_miss_hidden_by_global_recall(tmp_path: Path) -> None:
    docs, queries, trace, output = (tmp_path / p for p in ("d", "q", "t", "by-time"))
    _write(docs, [asdict(Document("best", 1, -1, [2])), asdict(Document("ok", 1, -1, [1]))])
    questions = [Query(str(i), 0, [1]) for i in range(100)] + [Query("rare", -1, [1])]
    _write(queries, map(asdict, questions))
    _write(
        trace,
        (
            {"id": q.id, "hits": [{"id": "ok" if q.id == "rare" else "best", "revision": 1}]}
            for q in questions
        ),
    )
    args = (docs, queries, "-k", "1", "--run", trace, "--min-recall", "0.99")
    baseline = _run(0, *args)
    counts = json.loads(baseline)
    assert counts["observed_invalid"] == 0
    assert (counts["observed_overlap"], counts["as_of_hits"]) == (100, 101)
    assert _run(1, *args, "--by-time", output, "--min-bucket-recall", "0.99") == baseline
    rare, common = _read(output)
    assert rare["first"] == "-1" and rare["counts"]["observed_overlap"] == 0
    assert common["first"] == "0" and common["counts"]["observed_overlap"] == 100


def test_micro_recall_and_undefined_bucket_precedence(tmp_path: Path) -> None:
    archive, queries, trace, output = (tmp_path / p for p in ("a", "q", "t", "by-time"))
    docs = [
        Document("a", 1, 0, [1]),
        Document("b", 1, 1, [1]),
        Document("a", 2, 2, None),
        Document("b", 2, 2, None),
    ]
    with DiskIndex.build(archive, docs, dimension=1):
        pass
    qs = [asdict(Query(str(t), t, [1])) for t in range(3)]
    hits = [asdict(Reference(key, 1)) for key in ("a", "b")]
    run = [{"id": str(t), "hits": hits if t == 1 else []} for t in range(3)]
    args = (archive, queries, "--archive", "--run", trace, "--bucket-ticks", "2", "--by-time")
    _write(queries, qs[:2])
    _write(trace, run[:2])
    # Recover 0/1 hits then 2/2. Micro recall is 2/3, mean per-query recall is 1/2.
    _run(0, *args, output, "--min-bucket-recall", "0.6")
    assert _read(output)[0]["counts"]["observed_overlap"] == 2
    _write(queries, qs)
    _write(trace, run)
    # A later bucket has zero expected hits. Even if the first bucket
    # failed the gate, undefined recall must prevent publication.
    for threshold in ("0", "1"):
        target = tmp_path / f"invalid-{threshold}"
        _run(2, *args, target, "--min-bucket-recall", threshold)
        assert not target.exists()
    unguarded = tmp_path / "unguarded"
    _run(0, *args, unguarded)
    assert _read(unguarded)[1]["counts"]["as_of_hits"] == 0


def test_default_width_merges_repeated_buckets_after_spilling(tmp_path: Path) -> None:
    archive, queries, output = (tmp_path / p for p in ("a", "q", "by-time"))
    docs = [Document("a", 1, MIN, [2]), Document("b", 1, 0, [-1])]
    with DiskIndex.build(archive, docs, dimension=1):
        pass
    # Each bucket is revisited after more than 256 distinct others.
    ticks = list(range(-160, 161))
    random.Random(19).shuffle(ticks)
    questions = [
        Query(f"{t}/{sign}", t, [sign], relevant=["b"]) for sign in (1, -1) for t in ticks
    ]
    _write(queries, map(asdict, questions))
    stdout = _run(0, archive, queries, "--archive", "--batch-size", "17", "--by-time", output)
    report = replay(VectorIndex(docs, dimension=1), questions, k=5)
    assert json.loads(stdout) == summarize(report)
    groups: dict[int, list[Result]] = defaultdict(list)
    for q in report["queries"]:
        groups[int(q["cutoff"])].append(q)
    for t, row in zip(sorted(ticks), _read(output), strict=True):
        group = groups[t]
        assert row == {
            "first": str(t),
            "last": str(t),
            "counts": summarize_results(group),
            "latest_status": _statuses(h for q in group for h in q["latest"]),
        }


def test_invalid_options_do_not_write_outputs(tmp_path: Path) -> None:
    target, other = tmp_path / "buckets", tmp_path / "report"
    by_time = ("--by-time", target)
    invalid: list[list[str | Path]] = [
        ["--bucket-ticks", "1"],
        [*by_time, "--bucket-ticks", "0"],
        [*by_time, "--bucket-ticks", "-1"],
        [*by_time, "--min-bucket-recall", "0.5"],
        ["--run", TRACE, "--min-bucket-recall", "0.5"],
    ]
    for threshold in ("nan", "-0.1", "1.01"):
        invalid.append([*by_time, "--run", TRACE, "--min-bucket-recall", threshold])
    for mode in ("--jsonl", "--html", "--out"):
        invalid.append([*by_time, mode, other])
    for args in invalid:
        _run(2, DOCS, QS, *args)
        assert not list(tmp_path.iterdir())


def test_no_clobber_or_partial_publication_on_late_failure(tmp_path: Path) -> None:
    target = tmp_path / "buckets"
    args = ("--by-time", target, "--batch-size", "1")
    broken = tmp_path / "broken"
    broken.write_text(QS.read_text() + QS.read_text().splitlines()[0] + "\n")
    _run(2, DOCS, broken, *args)
    assert list(tmp_path.iterdir()) == [broken]
    broken.write_text(TRACE.read_text() + '{"id":"extra","hits":[]}\n')
    _run(2, DOCS, QS, *args, "--run", broken)
    assert list(tmp_path.iterdir()) == [broken]
    _run(0, DOCS, QS, *args, "-k", "2", "--run", TRACE, "--min-bucket-recall", "1")
    original = target.read_bytes()
    assert original
    _run(2, DOCS, QS, *args)
    assert target.read_bytes() == original


def test_recall_gates_respect_the_exact_typed_decimal(tmp_path: Path) -> None:
    docs, qs, run = (tmp_path / name for name in ("docs", "qs", "run"))
    _write(docs, [asdict(Document("a", 1, 0, [1]))])
    _write(qs, [asdict(Query(str(i), 0, [1])) for i in range(3)])
    _write(
        run,
        [{"id": str(i), "hits": [asdict(Reference("a", 1))] if i else []} for i in range(3)],
    )
    args = (docs, qs, "--run", run)
    # Both cutoffs round to the same binary64 value as 2/3.
    for flag in ("--min-recall", "--min-bucket-recall"):
        for k, (value, exit_code) in enumerate(
            [
                ("0.666666666666666666666666666666666666", 0),
                ("0.666666666666666666666666666666666667", 1),
                ("1.0000000000000001", 2),
                ("-1e-999", 2),
                ("1e-999999999", 0),
            ]
        ):
            out = tmp_path / f"bucket{flag}{k}"
            _run(exit_code, *args, "--by-time", out, f"{flag}={value}")
            assert out.exists() == (exit_code != 2)
