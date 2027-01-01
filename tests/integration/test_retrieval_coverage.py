"""A missing retrieval and a recorded empty result carry different information."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest
from revision_index.coverage import _Ndcg, _p95
from revision_index.mlflow import open_run

DEMO = Path(__file__).resolve().parents[2] / "examples" / "retrieval"


def _cli(
    baseline: Path, challenger: Path, *flags: str, queries: Path = DEMO / "queries.jsonl"
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "revision_index.coverage",
            DEMO / "documents.jsonl",
            queries,
            "-k",
            "2",
            "--baseline",
            baseline,
            "--challenger",
            challenger,
            *flags,
        ],
        text=True,
        capture_output=True,
    )


def test_uses_both_one_sided_calls_and_keeps_missing_pairs_in_denominator(
    tmp_path: Path,
) -> None:
    panel = tmp_path / "queries"
    left, right = tmp_path / "left", tmp_path / "right"
    with panel.open("w") as stream:
        for key in "abcde":
            # The note is deleted at this cutoff, so e has no live relevance label.
            labels = ["guide" if key != "e" else "note"]
            print(
                json.dumps(dict(id=key, vector=[1, 0], cutoff=6, relevant=labels)),
                file=stream,
            )
    left.write_text(
        '{"id":"b","hits":[{"id":"guide","revision":2}]}\n'
        '{"id":"a","hits":[]}\n{"id":"e","hits":[]}\n'
    )
    right.write_text(
        '{"id":"e","hits":[]}\n{"id":"c","hits":[]}\n'
        '{"id":"a","hits":[{"id":"guide","revision":2}]}\n'
    )
    gaps = tmp_path / "missing.jsonl"
    result = _cli(
        left, right, "--batch-size", "2", "--missing-jsonl", str(gaps), queries=panel
    )
    assert result.returncode == 0, result.stderr
    assert list(map(json.loads, gaps.read_text().splitlines())) == [
        {"id": "b", "cutoff": "6", "missing": ["challenger"]},
        {"id": "c", "cutoff": "6", "missing": ["baseline"]},
        {"id": "d", "cutoff": "6", "missing": ["baseline", "challenger"]},
    ]
    report = json.loads(result.stdout)
    assert report["queries"] == 5 and report["judged_queries"] == 4
    assert report["observed"] == dict(baseline=3, challenger=3, paired=2)
    assert report["ndcg_delta"] == dict(
        paired_queries=1, observed=1, lower=-0.5, upper=0.5, winner="unknown"
    )
    assert report["challenger_p95_ns"] == dict(queries=0, observed=None, lower=0, upper=None)


def test_complete_rankings_collapse_the_interval() -> None:
    result = _cli(DEMO / "served.jsonl", DEMO / "challenger.jsonl")
    assert result.returncode == 0, result.stderr
    delta = json.loads(result.stdout)["ndcg_delta"]
    assert delta["winner"] == "baseline" and delta["paired_queries"] == 3
    assert delta["lower"] == delta["observed"] == delta["upper"]
    assert delta["observed"] == pytest.approx((1 / math.log2(3) - 1) / 3)


def test_empty_mlflow_export_is_allowed_only_for_diagnostics(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.write_text("  \n")
    with (
        pytest.raises(ValueError, match="empty MLflow export"),
        open_run(empty, retriever="retrieve"),
    ):
        pass
    both = _cli(empty, empty, "--retriever", "retrieve")
    assert both.returncode == 0, both.stderr
    assert json.loads(both.stdout)["ndcg_delta"] == dict(
        paired_queries=0, observed=None, lower=-1, upper=1, winner="unknown"
    )
    # A valid call on a query without live labels still gives us a clock.
    panel = tmp_path / "queries"
    panel.write_text('{"id":"q3","cutoff":6,"vector":[1,0],"relevant":["note"]}\n')
    trace = json.loads((DEMO / "traces.jsonl").read_bytes().splitlines()[0])
    selected = next(s for s in trace["data"]["spans"] if s["name"] == "retrieve")
    clock = selected["end_time_unix_nano"] - selected["start_time_unix_nano"]
    path = tmp_path / "partial"
    path.write_text(json.dumps(trace))
    result = _cli(
        empty, path, "--retriever", "retrieve", "--candidate-span", "search", queries=panel
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["observed"] == dict(baseline=0, challenger=1, paired=0)
    assert report["challenger_p95_ns"] == dict(
        queries=1, observed=clock, lower=clock, upper=clock
    )
    assert report["ndcg_delta"] == dict(
        paired_queries=0, observed=None, lower=None, upper=None, winner="unknown"
    )
    panel.write_text('{"id":"q3","cutoff":5,"vector":[1,0],"relevant":["guide"]}\n')
    error = _cli(empty, path, "--retriever", "retrieve", queries=panel)
    assert error.returncode == 2 and "cutoff mismatch" in error.stderr and not error.stdout


@pytest.mark.parametrize(
    "bad, message",
    [
        ('{"id":"extra","hits":[]}', "unexpected query id"),
        ('{"id":"q1","hits":[]}\n{"id":"q1","hits":[]}', "duplicate run query id"),
        ('{"id":"q1","hits":[{"id":"guide","revision":2}]}', "future"),
        ('{"id":"q3","hits":[{"id":"guide","revision":1}]}', "superseded"),
        (
            '{"id":"q3","hits":[{"id":"faq","revision":1},{"id":"faq","revision":1}]}',
            "duplicate",
        ),
    ],
)
def test_invalid_evidence_is_never_treated_as_missing(
    tmp_path: Path, bad: str, message: str
) -> None:
    path = tmp_path / "run"
    path.write_text(bad)
    gaps = tmp_path / "missing.jsonl"
    result = _cli(DEMO / "served.jsonl", path, "--missing-jsonl", str(gaps))
    assert result.returncode == 2 and message in result.stderr and not result.stdout
    assert not gaps.exists()


def test_ndcg_extrema_match_all_binary_completions() -> None:
    for a, b, c, d in product([0.0, 1.0, None], repeat=4):
        score = _Ndcg()
        score.add(a, b)
        score.add(c, d)
        report = score.summary()
        possible = [(0, 1) if v is None else (v,) for v in (a, b, c, d)]
        deltas = {(y - x + w - z) / 2 for x, y, z, w in product(*possible)}
        assert (report["lower"], report["upper"]) == (min(deltas), max(deltas))
        pairs = [y - x for x, y in ((a, b), (c, d)) if x is not None and y is not None]
        assert report["observed"] == (sum(pairs) / len(pairs) if pairs else None)
        if min(deltas) > 0:
            assert report["winner"] == "challenger"
        elif max(deltas) < 0:
            assert report["winner"] == "baseline"
        else:
            assert report["winner"] == ("tie" if deltas == {0} else "unknown")


def test_nearest_rank_limits_at_five_percent_missing() -> None:
    assert _p95(list(range(19, 0, -1)), 20) == dict(
        queries=19, observed=19, lower=18, upper=19
    )
    assert _p95(list(range(18, 0, -1)), 20) == dict(
        queries=18, observed=18, lower=17, upper=None
    )
    assert _p95([2**53 + 1], 20) == dict(queries=1, observed=2**53 + 1, lower=0, upper=None)
