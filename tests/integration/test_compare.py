"""Rollout decisions over two runs with one common historical reference."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
from revision_index._cli import read_documents
from revision_index.compare import iter_compare, summarize_changes
from revision_index.disk import DiskIndex
from revision_index.replay import Query, Readiness, Reference
from revision_index.retrieval import MAX_TICK, Document, VectorIndex

DEMO = Path(__file__).resolve().parents[2] / "examples" / "retrieval"


def _cli(*args: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "revision_index.compare_cli", *map(str, args)],
        text=True,
        capture_output=True,
        check=False,
    )


def test_rank_is_original_position_and_stale_target_earns_no_credit() -> None:
    last = 2**64 - 1
    docs = [
        Document("a", 0, 0, [1]),
        Document("a", last, MAX_TICK, [3]),
        Document("x", 1, 0, [2]),
    ]
    index = VectorIndex(docs, dimension=1)
    a, x, stale = Reference("a", last), Reference("x", 1), Reference("a", 0)
    q = Query("q", MAX_TICK, [1], relevant=["a"])
    (swap,) = iter_compare(index, [q], baseline={"q": [a, x]}, challenger={"q": [x, a]}, k=2)
    assert swap["baseline"]["target_rank"] == 1
    assert swap["challenger"]["target_rank"] == 2
    assert swap["published"]["before"] == swap["published"]["after"] == 2
    assert summarize_changes([swap])["target_demotions"] == 1
    (stale_row,) = iter_compare(
        index, [q], baseline={"q": [stale, a]}, challenger={"q": [stale]}, k=2
    )
    assert stale_row["baseline"]["target_rank"] == 2
    assert stale_row["challenger"]["target_rank"] is None
    assert stale_row["published"]["lost"][0]["revision"] == str(last)
    assert stale_row["cutoff"] == str(MAX_TICK)
    assert summarize_changes([stale_row])["target_losses"] == 1


def test_fallback_loss_identifies_missing_stage_without_cross_contamination() -> None:
    docs = [Document("pending", 1, 0, [4]), Document("ready", 1, 0, [3])]
    ready = Reference("ready", 1)
    before = {"q": [ready]}
    for pool, expected in [([ready], "dropped"), ([], "missed")]:
        (row,) = iter_compare(
            VectorIndex(docs, dimension=1),
            [Query("q", 3, [1])],
            k=1,
            baseline=before,
            challenger={"q": []},
            baseline_candidates=before,
            challenger_candidates={"q": pool},
            readiness=[Readiness("pending", 1, 4), Readiness("ready", 1, 1)],
        )
        assert row["published"]["before"] == row["published"]["after"] == 0
        assert row["searchable"]["before"] == 1 and row["searchable"]["after"] == 0
        assert row["searchable"]["lost"][0]["outcome"] == expected
        assert row["searchable"]["lost"][0]["candidate_rank"] == (1 if pool else None)
        assert summarize_changes([row])["searchable"]["regressed_queries"] == 1


def _tie(tmp_path: Path) -> list[object]:
    queries = tmp_path / "queries"
    queries.write_text(
        '{"id":"a","vector":[1,0],"cutoff":3,"snapshot":"en","relevant":["guide"]}\n'
        '{"id":"b","vector":[1,0],"cutoff":3,"snapshot":"fr","relevant":["guide"]}\n'
    )
    for filename, winner, loser in [("before", "a", "b"), ("after", "b", "a")]:
        (tmp_path / filename).write_text(
            json.dumps({"id": winner, "hits": [{"id": "guide", "revision": 1}]})
            + "\n"
            + json.dumps({"id": loser, "hits": []})
            + "\n"
        )
    return [
        DEMO / "documents.jsonl",
        queries,
        "-k",
        1,
        "--baseline",
        tmp_path / "before",
        "--challenger",
        tmp_path / "after",
        "--batch-size",
        1,
    ]


def test_net_tie_hides_a_slice_regression(tmp_path: Path) -> None:
    args = _tie(tmp_path)
    accepted = _cli(*args, "--max-recall-drop", "0")
    assert accepted.returncode == 0, accepted.stderr
    summary = json.loads(accepted.stdout)
    assert summary["published"]["before"] == summary["published"]["after"] == 1
    assert summary["published"]["regressed_queries"] == summary["target_losses"] == 1
    assert summary["published"]["improved_queries"] == summary["target_gains"] == 1
    decision = _cli(
        *args,
        "--by-snapshot",
        tmp_path / "slices",
        "--max-snapshot-drop",
        "0",
        "--max-target-losses",
        0,
        "--jsonl",
        tmp_path / "changes",
    )
    assert decision.returncode == 1, decision.stderr
    assert set(json.loads(decision.stdout)["failures"]) == {
        "max_snapshot_drop",
        "max_target_losses",
    }
    en, fr = map(json.loads, (tmp_path / "slices").read_bytes().splitlines())
    assert en["snapshot"] == "en" and en["published"]["after"] == 0 and en["failed"]
    assert fr["snapshot"] == "fr" and fr["published"]["after"] == 1 and not fr["failed"]
    a, b = map(json.loads, (tmp_path / "changes").read_bytes().splitlines())
    assert a["published"]["lost"][0]["id"] == "guide"
    assert b["published"]["gained"][0]["id"] == "guide"


def test_late_input_error_does_not_publish(tmp_path: Path) -> None:
    args = _tie(tmp_path)
    (tmp_path / "after").write_text('{"id":"a","hits":[]}\n')
    initial = set(tmp_path.iterdir())
    result = _cli(*args, "--jsonl", tmp_path / "rows", "--by-snapshot", tmp_path / "groups")
    assert result.returncode == 2 and "challenger" in result.stderr and "b" in result.stderr
    assert not result.stdout and set(tmp_path.iterdir()) == initial


def test_rejects_unexpected_query_after_last_match(tmp_path: Path) -> None:
    args = _tie(tmp_path)
    with (tmp_path / "before").open("a") as file:
        print('{"id":"extra","hits":[]}', file=file)
    result = _cli(*args, "--jsonl", tmp_path / "rows")
    assert (
        result.returncode == 2
        and "baseline" in result.stderr
        and "unexpected" in result.stderr
    )
    assert not (tmp_path / "rows").exists()


def test_mlflow_roundtrip_and_zero_change(tmp_path: Path) -> None:
    result = _cli(
        DEMO / "documents.jsonl",
        DEMO / "queries.jsonl",
        "-k",
        2,
        "--baseline",
        DEMO / "traces.jsonl",
        "--challenger",
        DEMO / "traces.jsonl",
        "--retriever",
        "retrieve",
        "--candidate-span",
        "search",
        "--readiness",
        DEMO / "ready.jsonl",
        "--jsonl",
        tmp_path / "changes",
        "--max-searchable-drop",
        "0",
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["published"]["before"] == summary["searchable"]["after"] == 3
    assert summary["searchable"]["targets"] == 5
    for line in (tmp_path / "changes").read_bytes().splitlines():
        change = json.loads(line)
        assert change["baseline"] == change["challenger"]
        assert change["baseline"]["span"]["trace_id"].startswith("tr-")
        assert change["baseline"]["span"] != change["baseline"]["candidate_span"]
        assert not change["published"]["lost"] and not change["searchable"]["gained"]
        assert "text" not in change and "vector" not in change


def test_undefined_gate_and_no_clobber(tmp_path: Path) -> None:
    args = _tie(tmp_path)
    result = _cli(*args, "--max-searchable-drop", "0")
    assert result.returncode == 2 and "--readiness" in result.stderr
    output = tmp_path / "keep"
    output.write_text("existing")
    assert _cli(*args, "--jsonl", output).returncode == 2
    assert output.read_text() == "existing"


def test_invalid_challenger_fails_without_a_threshold(tmp_path: Path) -> None:
    args = _tie(tmp_path)
    file = tmp_path / "after"
    file.write_text(file.read_text().replace('"revision": 1', '"revision": 2'))
    result = _cli(*args)
    assert result.returncode == 1
    summary = json.loads(result.stdout)
    assert summary["challenger_invalid"] == 1 and summary["failures"] == [
        "challenger_invalid"
    ]
    recovery = _cli(*args[:4], "--baseline", file, "--challenger", tmp_path / "before")
    assert recovery.returncode == 0
    assert json.loads(recovery.stdout)["baseline_invalid"] == 1


def test_exact_thresholds_and_undefined_slices(tmp_path: Path) -> None:
    args = _tie(tmp_path)
    with (tmp_path / "queries").open("a") as queries:
        print('{"id":"c","vector":[1,0],"cutoff":4,"snapshot":"en"}', file=queries)
    with (tmp_path / "before").open("a") as left, (tmp_path / "after").open("a") as right:
        print('{"id":"c","hits":[{"id":"guide","revision":2}]}', file=left)
        print('{"id":"c","hits":[]}', file=right)
    for digit, code in [("3", 1), ("4", 0)]:
        result = _cli(*args, "--max-recall-drop", "0." + "3" * 38 + digit)
        assert result.returncode == code, result.stderr
    snapshots = tmp_path / "groups"
    assert _cli(*args, "--by-snapshot", snapshots, "--max-snapshot-drop", 1).returncode == 0
    snapshots.unlink()
    path = tmp_path / "queries"
    path.write_text(
        path.read_text().replace(
            '"cutoff":4,"snapshot":"en"', '"cutoff":0,"snapshot":"isolated"'
        )
    )
    result = _cli(
        *args,
        "--by-snapshot",
        snapshots,
        "--max-snapshot-drop",
        1,
        "--jsonl",
        tmp_path / "rows",
    )
    assert result.returncode == 2 and "isolated" in result.stderr
    assert not snapshots.exists() and not (tmp_path / "rows").exists()


def test_limited_html_keeps_late_losses_and_whole_panel_counts(tmp_path: Path) -> None:
    args = _tie(tmp_path)
    queries = tmp_path / "queries"
    # The gain appears first. The later loss must make it into the one-row explorer.
    queries.write_text("\n".join(reversed(queries.read_text().splitlines())))
    title = '</script><img src="https://invalid/"> & —'
    page = tmp_path / "review.html"
    output = tmp_path / "out"
    result = _cli(
        *args,
        "--html",
        page,
        "--html-limit",
        1,
        "--title",
        title,
        "--by-snapshot",
        tmp_path / "groups",
        "--max-snapshot-drop",
        0,
        "--max-target-losses",
        0,
        "--jsonl",
        output,
    )
    assert result.returncode == 1, result.stderr
    assert [json.loads(line)["id"] for line in output.read_bytes().splitlines()] == ["b", "a"]
    html = page.read_text()
    assert title not in html and "<img" not in html
    found = re.search(r'id="comparison">(.*?)</script>', html)
    assert found
    embedded = json.loads(found[1])
    assert embedded["title"] == title
    assert embedded["failed_snapshots"] == {"count": 1, "examples": ["en"]}
    assert embedded["limits"] == {"max_target_losses": "0", "max_snapshot_drop": "0"}
    assert [r["id"] for r in embedded["queries"]] == ["a"]
    assert embedded["summary"]["queries"] == 2
    assert dict(**embedded["summary"], failures=embedded["failures"]) == json.loads(
        result.stdout
    )


def test_reopened_snapshot_totals_include_later_batches(tmp_path: Path) -> None:
    args = _tie(tmp_path)
    groups = tmp_path / "groups"
    with (
        (tmp_path / "queries").open("w") as queries,
        (tmp_path / "before").open("w") as left,
        (tmp_path / "after").open("w") as right,
    ):
        for i in range(514):
            key = str(i)
            print(
                json.dumps(dict(id=key, vector=[1, 0], cutoff=3, snapshot=f"s{i % 257}")),
                file=queries,
            )
            hit = [{"id": "guide", "revision": 1}]
            print(json.dumps(dict(id=key, hits=hit)), file=left)
            print(json.dumps(dict(id=key, hits=hit if i < 513 else [])), file=right)
    result = _cli(
        *args, "--by-snapshot", groups, "--max-snapshot-drop", "0.4999999999999999999"
    )
    assert result.returncode == 1, result.stderr
    slices = [json.loads(line) for line in groups.read_bytes().splitlines()]
    assert [s["snapshot"] for s in slices] == sorted(f"s{i}" for i in range(257))
    assert all(s["queries"] == s["published"]["before"] == 2 for s in slices)
    assert [s["snapshot"] for s in slices if s["failed"]] == ["s256"]


def test_archive_and_parquet_match_json(tmp_path: Path) -> None:
    args = _tie(tmp_path)
    json_path = DEMO / "documents.jsonl"
    archive = tmp_path / "index"
    with DiskIndex.build(archive, read_documents(json_path, parquet=False), dimension=2):
        pass
    for source, target in [(json_path, "d"), (tmp_path / "queries", "q")]:
        rows = [json.loads(line) for line in source.read_bytes().splitlines()]
        pl.DataFrame(rows, schema_overrides={"vector": pl.List(pl.Float32)}).write_parquet(
            tmp_path / target, row_group_size=1
        )
    std = _cli(*args)
    assert std.returncode == 0
    for panel in [
        (archive, args[1], "--archive", "--verify"),
        (archive, tmp_path / "q", "--archive", "--parquet"),
        (tmp_path / "d", tmp_path / "q", "--parquet"),
    ]:
        result = _cli(*panel, *args[2:])
        assert result.returncode == 0, result.stderr
        assert result.stdout == std.stdout


@pytest.mark.parametrize(
    "options",
    [
        ("--html-limit", "1"),
        ("--max-recall-drop", "NaN"),
        ("--retriever", ""),
        ("--max-regressions", "-1"),
        ("--max-searchable-regressions", "0"),
        ("--max-snapshot-drop", "0"),
        ("--candidate-span", "search"),
        ("--retriever", "retrieve", "--candidate-span", ""),
    ],
)
def test_invalid_controls_are_input_errors(tmp_path: Path, options: tuple[str, ...]) -> None:
    result = _cli(*_tie(tmp_path), *options)
    assert result.returncode == 2 and "Traceback" not in result.stderr
    assert not result.stdout
