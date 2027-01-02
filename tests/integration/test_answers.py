"""End-to-end tests for the vector-free answer audit. No tracking SDK required."""

from __future__ import annotations

import json
import subprocess
import sys
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

_EVALUATION = sha256(b"reviewed questions and references").hexdigest()
_ANSWER = sha256(b"Sales rose.").hexdigest()


def _refs(keys: str) -> list[dict[str, Any]]:
    return [{"id": key, "revision": 1} for key in keys]


def _inputs(n: int, cutoff: int = 3) -> dict[str, Any]:
    return {
        "query_id": str(n),
        "cutoff": cutoff,
        "snapshot": "SNAPSHOT",
        "evaluation": _EVALUATION,
    }


def _query(n: int, relevant: str = "a", *, abstain: bool = False) -> dict[str, Any]:
    return {
        **_inputs(n),
        "should_abstain": abstain,
        "relevant": _refs(relevant),
    }


def _encoded(n: int, width: int = 8) -> str:
    return b64encode(n.to_bytes(width)).decode()


def _claim(n: int, contains: bool) -> dict[str, Any]:
    return {
        "query_id": str(n),
        "trace_id": f"tr-{n:032x}",
        "claim_contains_reference": contains,
    }


def _trace(
    n: int,
    search: str = "ab",
    retrieve: str = "ab",
    context: str = "ab",
    citations: str = "a",
    *,
    gate: bool = True,
    claims: list[dict[str, Any]] | None = None,
    answer_sha256: str | None = None,
    trace_number: int | None = None,
) -> dict[str, Any]:
    def documents(keys: str) -> list[dict[str, Any]]:
        return [
            {"id": key, "metadata": {"revision": 1}, "page_content": "private text"}
            for key in keys
        ]

    trace_number = n if trace_number is None else trace_number
    trace_id = f"tr-{trace_number:032x}"
    answer = {
        "gate_passed": gate,
        "abstained": not citations,
        "context": _refs(context),
        "citations": _refs(citations),
    }
    if claims is not None:
        answer["claims"] = claims
    if answer_sha256 is not None:
        answer["answer_sha256"] = answer_sha256
    spans = []
    for i, (name, output) in enumerate(
        [
            ("answer", answer),
            ("retrieve", documents(retrieve)),
            ("search", documents(search)),
        ],
        1,
    ):
        spans.append(
            {
                "name": name,
                "trace_id": _encoded(trace_number, 16),
                "span_id": _encoded(i),
                "parent_span_id": _encoded(i - 1) if i > 1 else None,
                "start_time_unix_nano": i,
                "end_time_unix_nano": 10 - i,
                "status": {"code": "STATUS_CODE_OK"},
                "attributes": {
                    "mlflow.traceRequestId": json.dumps(trace_id),
                    "mlflow.spanType": '"CHAIN"' if i == 1 else '"RETRIEVER"',
                    "mlflow.spanInputs": json.dumps(_inputs(n)),
                    "mlflow.spanOutputs": json.dumps(output),
                },
            }
        )
    return {"info": {"trace_id": trace_id, "state": "OK"}, "data": {"spans": spans}}


def _run(
    path: Path,
    queries: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    baseline: list[dict[str, Any]] | None = None,
    corpus: str = "abc",
    *,
    claims: list[dict[str, Any]] | None = None,
    baseline_claims: list[dict[str, Any]] | None = None,
    support: list[dict[str, Any]] | None = None,
    baseline_support: list[dict[str, Any]] | None = None,
) -> subprocess.CompletedProcess[str]:
    docs = [dict(ref, available_at=4 if ref["id"] == "f" else 3) for ref in _refs(corpus)]
    corpus_path = path / "corpus.jsonl"
    corpus_path.write_bytes(b"".join(json.dumps(row).encode() + b"\r\n" for row in docs))
    digest = sha256(corpus_path.read_bytes()).hexdigest()

    def write(name: str, rows: list[dict[str, Any]]) -> str:
        file = path / f"{name}.jsonl"
        data = "".join(json.dumps(row) + "\n" for row in rows)
        file.write_text(data.replace("SNAPSHOT", digest), encoding="utf-8")
        return str(file)

    args = [
        "--corpus",
        str(corpus_path),
        "--queries",
        write("queries", queries),
        "--traces",
        write("traces", traces),
    ]
    if baseline is not None:
        args.extend(["--baseline", write("baseline", baseline)])
    if claims is not None:
        args.extend(["--claims", write("claims", claims)])
    if baseline_claims is not None:
        args.extend(["--baseline-claims", write("baseline-claims", baseline_claims)])
    if support is not None:
        args.extend(["--support", write("support", support)])
    if baseline_support is not None:
        args.extend(["--baseline-support", write("baseline-support", baseline_support)])
    return subprocess.run(
        [sys.executable, "-m", "revision_index.answers", *args],
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(
    "before,after,status", [("before", "after", 0), ("after", "before", 1)]
)
def test_recorded_filing_answers(before: str, after: str, status: int) -> None:
    example = Path(__file__).resolve().parents[2] / "examples" / "filing_answers"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "revision_index.answers",
            "--corpus",
            "corpus.jsonl",
            "--queries",
            "queries.jsonl",
            "--traces",
            f"{after}-traces.jsonl",
            "--claims",
            f"{after}-claims.jsonl",
            "--baseline",
            f"{before}-traces.jsonl",
            "--baseline-claims",
            f"{before}-claims.jsonl",
        ],
        cwd=example,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == status, result.stderr
    report = json.loads(result.stdout)
    changes = report["changes"]
    direction = "regressions" if status else "improvements"
    nike, costco, trading, exports = (
        json.loads(line)["query_id"]
        for line in (example / "queries.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert set(changes[direction]) == {nike, costco, trading}
    assert set(changes["claims"][direction]) == {nike, costco}
    assert changes["stages"]["search"][direction] == [nike]
    outcomes = {row["query_id"]: row["diagnosis"] for row in report["queries"]}
    assert outcomes[exports] == "search_miss"


def test_distinguish_lost_evidence_from_abstention(tmp_path: Path) -> None:
    queries = [_query(1, ""), *(_query(n) for n in range(2, 8)), _query(8, "ac")]
    queries.extend([_query(9, "", abstain=True), _query(10, "", abstain=True)])
    traces = [
        _trace(1),
        _trace(2, "", "", "", "", gate=False),
        _trace(3, "ab", "b", "b", "b"),
        _trace(4, context="b", citations="b"),
        _trace(5, context="", citations="", gate=False),
        _trace(6, citations=""),
        _trace(7, citations="b"),
        _trace(8, "b", "b", "bc", "c"),  # A neighbor rescued the miss.
        _trace(9),
        _trace(10, context="", citations="", gate=False),
    ]
    traces[0]["data"]["spans"].reverse()
    result = _run(tmp_path, queries, traces)
    assert result.returncode == 0, result.stderr
    assert "private" not in result.stdout
    report = json.loads(result.stdout)
    assert report["snapshot"] == sha256((tmp_path / "corpus.jsonl").read_bytes()).hexdigest()
    assert report["evaluation"] == _EVALUATION
    rows = {row["query_id"]: row for row in report["queries"]}
    expected = {
        "1": "missing_reference",
        "2": "search_miss",
        "3": "ranking_loss",
        "4": "context_loss",
        "5": "gate_rejection",
        "6": "downstream_abstention",
        "7": "wrong_citation",
        "8": "cited_reference",
        "9": "unexpected_answer",
        "10": "intentional_abstention",
    }
    assert {key: row["diagnosis"] for key, row in rows.items()} == expected
    assert rows["8"]["first_rank"] == {
        "search": None,
        "retrieve": None,
        "context": 2,
        "citations": 1,
    }
    assert report["summary"] == {
        "queries": 10,
        "answerable": 8,
        "with_reference": 7,
        "expected_abstentions": 2,
        "stage_hits": {"search": 5, "retrieve": 4, "context": 3, "citations": 1},
        "diagnoses": dict.fromkeys(expected.values(), 1),
    }
    assert _run(tmp_path, queries[::-1], traces[::-1]).stdout == result.stdout


def test_gate_per_query_despite_net_improvement(tmp_path: Path) -> None:
    queries = [_query(n) for n in range(1, 5)] + [_query(5, "", abstain=True)]
    before = [_trace(1), *(_trace(n, citations="b") for n in range(2, 6))]
    after = [_trace(1, citations="b"), *(_trace(n) for n in range(2, 6))]
    result = _run(tmp_path, queries, after, before[::-1])
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["baseline"]["stage_hits"]["citations"] == 1
    assert report["changes"]["improvements"] == ["2", "3", "4"]
    assert report["changes"]["regressions"] == ["1"]
    assert report["changes"]["stages"]["citations"]["regressions"] == ["1"]
    before[4] = _trace(5, context="", citations="", gate=False)
    result = _run(tmp_path, queries, after, before)
    assert result.returncode == 1, result.stderr
    assert json.loads(result.stdout)["changes"]["regressions"] == ["1", "5"]


def test_neighbor_rescue_reports_stage_loss_without_blocking(tmp_path: Path) -> None:
    before = [_trace(1)]
    after = [_trace(1, "b", "b", "ba", "a")]
    result = _run(tmp_path, [_query(1)], after, before)
    assert result.returncode == 0, result.stderr
    changes = json.loads(result.stdout)["changes"]
    assert not changes["regressions"]
    assert changes["stages"]["search"]["regressions"] == ["1"]
    assert changes["stages"]["retrieve"]["regressions"] == ["1"]
    assert not changes["stages"]["context"]["regressions"]


def test_claim_loss_blocks_even_when_citations_are_unchanged(tmp_path: Path) -> None:
    traces = [_trace(1), _trace(2)]
    result = _run(
        tmp_path,
        [_query(1), _query(2)],
        traces,
        traces,
        claims=[_claim(2, True), _claim(1, False)],
        baseline_claims=[_claim(1, True), _claim(2, False)],
    )
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["summary"]["claim_contains_reference"] == 1
    assert report["baseline"] == report["summary"]
    assert [row["claim_contains_reference"] for row in report["queries"]] == [False, True]
    assert report["summary"]["diagnoses"] == {"cited_reference": 2}
    assert not report["changes"]["regressions"]
    assert report["changes"]["claims"] == {"improvements": ["2"], "regressions": ["1"]}


@pytest.mark.parametrize(
    "claims",
    [
        [],
        [_claim(1, False), _claim(1, False)],
        [_claim(1, False), _claim(2, False)],
        [_claim(2, False) | {"query_id": "1"}],
        [_claim(1, True)],
        [_claim(1, False) | {"claim_contains_reference": 0}],
    ],
)
def test_claims_must_match_every_query_trace_and_citation(
    tmp_path: Path, claims: list[dict[str, Any]]
) -> None:
    result = _run(tmp_path, [_query(1)], [_trace(1, citations="b")], claims=claims)
    assert result.returncode == 2 and not result.stdout


def test_claim_comparison_requires_both_sides(tmp_path: Path) -> None:
    query, traces, claims = [_query(1)], [_trace(1)], [_claim(1, False)]
    for before, current, previous in [
        (None, claims, claims),
        (traces, claims, None),
        (traces, None, claims),
        (traces, claims, []),
    ]:
        result = _run(
            tmp_path, query, traces, before, claims=current, baseline_claims=previous
        )
        assert result.returncode == 2 and not result.stdout


def _bound(digest: str, citations: str = "a") -> dict[str, Any]:
    return {"sha256": digest, "citations": _refs(citations)}


@pytest.mark.parametrize(
    "claims",
    [
        [],
        [_bound("a" * 64, "")],
        [_bound("a" * 64, "aa")],
        [_bound("a" * 64, "b")],
        [_bound("a" * 64, "ab")],
        [_bound("a" * 64), _bound("a" * 64)],
        [_bound("A" * 64)],
        [_bound("a" * 63)],
        [_bound("x" * 64)],
    ],
)
def test_bad_claim_bindings_fail_even_without_verdicts(
    tmp_path: Path, claims: list[dict[str, Any]]
) -> None:
    result = _run(tmp_path, [_query(1)], [_trace(1, claims=claims)])
    assert result.returncode == 2 and not result.stdout
    assert "traces.jsonl:1:" in result.stderr


def test_every_citation_must_belong_to_a_claim(tmp_path: Path) -> None:
    claim = _bound("a" * 64)
    for citations in ("ab", ""):
        trace = _trace(1, citations=citations, claims=[claim])
        result = _run(tmp_path, [_query(1)], [trace])
        assert result.returncode == 2 and not result.stdout


def _support(n: int, *verdicts: str) -> dict[str, Any]:
    return {
        "query_id": str(n),
        "trace_id": f"tr-{n:032x}",
        "claims": [
            _bound("abc"[i] * 64) | {"verdict": verdict} for i, verdict in enumerate(verdicts)
        ],
    }


def test_score_all_claims_and_keep_abstentions_separate(tmp_path: Path) -> None:
    first, second = _bound("a" * 64, "ab"), _bound("b" * 64)
    traces = [
        _trace(1, citations="ab", claims=[first, second]),
        _trace(2, citations="ab", claims=[first, second]),
        _trace(3, citations="", claims=[]),
    ]
    queries = [_query(1), _query(2), _query(3, "", abstain=True)]
    without = _run(tmp_path, queries, traces)
    assert without.returncode == 0 and "support" not in without.stdout
    reviews = [_support(2, "supported", "unclear"), _support(1, "unsupported", "unclear")]
    for review in reviews:
        review["claims"][0]["citations"] = _refs("ab")
    result = _run(tmp_path, queries, traces, support=[_support(3), *reviews])
    assert result.returncode == 0, result.stderr
    assert "a" * 64 not in result.stdout and "b" * 64 not in result.stdout
    report = json.loads(result.stdout)
    assert report["summary"]["support"] == {
        "answers": {"supported": 0, "unclear": 1, "unsupported": 1, "abstained": 1},
        "claims": {"supported": 1, "unclear": 2, "unsupported": 1},
    }
    assert "relevance" not in report["summary"]
    one, two, three = report["queries"]
    assert one["claim_support"] == ["unsupported", "unclear"]
    assert one["answer_support"] == "unsupported"
    assert two["answer_support"] == "unclear"
    assert three["claim_support"] == [] and three["answer_support"] == "abstained"


def test_incomplete_or_misaligned_support_is_not_scored(tmp_path: Path) -> None:
    trace = _trace(1, claims=[_bound("a" * 64), _bound("b" * 64)])
    row = _support(1, "supported", "supported")
    first, second = row["claims"]
    for rows in [
        [],
        [row, row],
        [row, _support(2)],
        [row | {"trace_id": "old"}],
        [row | {"claims": [first]}],
        [row | {"claims": [first, first]}],
        [row | {"claims": [second, first]}],
        [row | {"claims": [first, second | {"sha256": "c" * 64}]}],
        [row | {"claims": [first, second | {"verdict": "maybe"}]}],
        [row | {"claims": [first, second | {"verdict": True}]}],
        [row | {"claims": None}],
    ]:
        result = _run(tmp_path, [_query(1)], [trace], support=rows)
        assert result.returncode == 2 and not result.stdout
        assert "support.jsonl" in result.stderr


def test_support_requires_exact_citations_per_claim(tmp_path: Path) -> None:
    claims = [_bound("a" * 64, "ab"), _bound("b" * 64)]
    trace = _trace(1, citations="ab", claims=claims)
    row = _support(1, "supported", "supported")
    first, second = row["claims"]
    for reviews in [
        [first, second | {"citations": _refs("ab")}],
        [first | {"citations": _refs("ba")}, second],
        [first | {"citations": _refs("ab")}, {"sha256": "b" * 64, "verdict": "supported"}],
        [
            first | {"citations": _refs("ab")},
            second | {"citations": [{"id": "a", "revision": True}]},
        ],
    ]:
        result = _run(tmp_path, [_query(1)], [trace], support=[row | {"claims": reviews}])
        assert result.returncode == 2 and not result.stdout
        assert "support.jsonl:1:" in result.stderr


def test_paired_support_rejects_rebound_trace_even_with_matching_reviews(
    tmp_path: Path,
) -> None:
    original = [_bound("a" * 64, "a"), _bound("b" * 64, "b")]
    for citations, updated in [
        ("ab", [_bound("a" * 64, "b"), _bound("b" * 64, "a")]),
        ("ab", original[::-1]),
        ("ab", [_bound("c" * 64), original[1]]),
        ("ba", original),
    ]:
        traces = [_trace(1, citations=citations, claims=updated)]
        before = [_trace(1, citations="ab", claims=original)]
        reviews = [
            _support(1) | {"claims": [c | {"verdict": "supported"} for c in claims]}
            for claims in (updated, original)
        ]
        result = _run(
            tmp_path,
            [_query(1)],
            traces,
            before,
            support=[reviews[0]],
            baseline_support=[reviews[1]],
        )
        assert result.returncode == 2 and not result.stdout
        assert "baseline.jsonl:1:" in result.stderr


def test_support_rejects_reusing_a_trace_for_another_query(tmp_path: Path) -> None:
    claims = [_bound("a" * 64)]
    result = _run(
        tmp_path,
        [_query(1), _query(2)],
        [_trace(1, claims=claims), _trace(2, claims=claims)],
        [_trace(1, claims=claims, trace_number=2), _trace(2, claims=claims, trace_number=1)],
        support=[_support(1, "supported"), _support(2, "supported")],
        baseline_support=[
            _support(2, "supported") | {"query_id": "1"},
            _support(1, "supported") | {"query_id": "2"},
        ],
    )
    assert result.returncode == 2 and not result.stdout
    assert "baseline.jsonl:1:" in result.stderr


def test_support_requires_traced_claims_even_for_abstentions(tmp_path: Path) -> None:
    for trace, verdict in [
        (_trace(1), _support(1, "supported")),
        (_trace(1, citations=""), _support(1)),
        (_trace(1, citations="", claims=[]), _support(1, "unclear")),
    ]:
        result = _run(tmp_path, [_query(1)], [trace], support=[verdict])
        assert result.returncode == 2 and not result.stdout


def test_new_unverified_answer_blocks_despite_unchanged_citations(tmp_path: Path) -> None:
    traces = [_trace(i, claims=[_bound("a" * 64)]) for i in range(1, 5)]
    clauses = [_claim(i, True) for i in range(1, 5)]
    result = _run(
        tmp_path,
        [_query(i) for i in range(1, 5)],
        traces,
        traces,
        claims=clauses,
        baseline_claims=clauses,
        baseline_support=[
            _support(1, "supported"),
            _support(2, "unsupported"),
            _support(3, "unclear"),
            _support(4, "unclear"),
        ],
        support=[
            _support(1, "unsupported"),
            _support(2, "supported"),
            _support(3, "supported"),
            _support(4, "unsupported"),
        ],
    )
    assert result.returncode == 1, result.stderr
    report = json.loads(result.stdout)
    assert report["baseline"]["support"]["answers"]["supported"] == 1
    assert report["summary"]["support"]["answers"]["supported"] == 2
    changes = report["changes"]
    assert changes["regressions"] == changes["claims"]["regressions"] == []
    assert changes["support"] == {"improvements": ["2", "3"], "regressions": ["1"]}


def test_support_gate_counts_abstaining_as_safe_but_does_not_override_citation_loss(
    tmp_path: Path,
) -> None:
    emitted = [_trace(1, claims=[_bound("a" * 64)])]
    abstained = [_trace(1, citations="", claims=[], trace_number=2)]
    uncertain, empty = [_support(1, "unclear")], [_support(2) | {"query_id": "1"}]
    forward = _run(
        tmp_path, [_query(1)], abstained, emitted, support=empty, baseline_support=uncertain
    )
    assert forward.returncode == 1, forward.stderr
    changes = json.loads(forward.stdout)["changes"]
    assert changes["regressions"] == ["1"]
    assert changes["support"]["improvements"] == ["1"]
    reverse = _run(
        tmp_path, [_query(1)], emitted, abstained, support=uncertain, baseline_support=empty
    )
    assert reverse.returncode == 1, reverse.stderr
    assert json.loads(reverse.stdout)["changes"]["support"]["regressions"] == ["1"]


def test_support_comparison_requires_both_sides(tmp_path: Path) -> None:
    traces = [_trace(1, claims=[_bound("a" * 64)])]
    support = [_support(1, "supported")]
    for before, current, previous in [
        (None, support, support),
        (traces, support, None),
        (traces, None, support),
        (traces, support, []),
    ]:
        result = _run(
            tmp_path, [_query(1)], traces, before, support=current, baseline_support=previous
        )
        assert result.returncode == 2 and not result.stdout


def test_relevance_binds_to_exact_answer_even_if_duplicate_claims_collapse(
    tmp_path: Path,
) -> None:
    repeated = sha256(b"Sales rose. Sales rose.").hexdigest()
    claims = [_bound(_ANSWER)]
    row = _support(1) | {
        "claims": [claims[0] | {"verdict": "supported"}],
        "answer_relevance": "responsive",
    }
    for traced, scored in (
        (_ANSWER, None),
        (None, _ANSWER),
        (None, None),
        (_ANSWER, repeated),
        (_ANSWER.upper(), _ANSWER.upper()),
    ):
        vote = row if scored is None else row | {"answer_sha256": scored}
        trace = _trace(1, claims=claims, answer_sha256=traced)
        result = _run(tmp_path, [_query(1)], [trace], support=[vote])
        assert result.returncode == 2 and not result.stdout
        assert "answer_sha256" in result.stderr
    result = _run(
        tmp_path,
        [_query(1)],
        [_trace(1, claims=claims, answer_sha256=repeated)],
        [_trace(1, claims=claims, answer_sha256=_ANSWER)],
        support=[row | {"answer_sha256": repeated}],
        baseline_support=[row | {"answer_sha256": _ANSWER}],
    )
    assert result.returncode == 2 and not result.stdout
    assert "trace ID reused" in result.stderr


def test_relevance_rejects_answer_digest_on_either_side_of_an_abstention(
    tmp_path: Path,
) -> None:
    row = _support(1) | {"answer_relevance": "abstained"}
    for traced, vote in [(None, row | {"answer_sha256": _ANSWER}), (_ANSWER, row)]:
        trace = _trace(1, citations="", claims=[], answer_sha256=traced)
        result = _run(tmp_path, [_query(1)], [trace], support=[vote])
        assert result.returncode == 2 and not result.stdout
        assert "answer_sha256" in result.stderr


def test_relevance_applies_to_the_whole_answer_independently_of_support(
    tmp_path: Path,
) -> None:
    claims = [_bound("a" * 64), _bound("b" * 64)]
    result = _run(
        tmp_path,
        [_query(1), _query(2), _query(3), _query(4, "", abstain=True), _query(5)],
        [
            *[_trace(i, claims=claims, answer_sha256=_ANSWER) for i in range(1, 5)],
            _trace(5, citations="", claims=[]),
        ],
        support=[
            _support(1, "supported", "supported")
            | {"answer_relevance": "nonresponsive", "answer_sha256": _ANSWER},
            _support(2, "supported", "unsupported")
            | {"answer_relevance": "responsive", "answer_sha256": _ANSWER},
            _support(3, "supported", "supported")
            | {"answer_relevance": "responsive", "answer_sha256": _ANSWER},
            _support(4, "supported", "supported")
            | {"answer_relevance": "nonresponsive", "answer_sha256": _ANSWER},
            _support(5) | {"answer_relevance": "abstained"},
        ],
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["queries"][0]["answer_relevance"] == "nonresponsive"
    assert report["queries"][0]["answer_support"] == "supported"
    assert report["summary"]["relevance"] == {
        "answers": {"responsive": 2, "nonresponsive": 2, "unclear": 0, "abstained": 1},
        "supported_responsive": 1,
        "supported_nonresponsive": 2,
        "answerable_supported_responsive": 1,
        "answerable_supported_nonresponsive": 1,
    }


def test_relevance_must_match_emission_and_cover_both_runs(tmp_path: Path) -> None:
    traces = [
        _trace(1, claims=[_bound("a" * 64)], answer_sha256=_ANSWER),
        _trace(2, citations="", claims=[]),
    ]
    queries = [_query(1), _query(2)]
    answer, decline = _support(1, "supported"), _support(2)
    old = [answer, decline]
    full = [
        answer | {"answer_relevance": "responsive", "answer_sha256": _ANSWER},
        decline | {"answer_relevance": "abstained"},
    ]
    for current, previous in [
        (full, old),
        (old, full),
        ([answer | {"answer_sha256": _ANSWER}, decline], old),
        ([answer, decline | {"answer_sha256": _ANSWER}], old),
        ([answer, full[1]], full),
        (full, [full[0], decline]),
        ([full[0], decline | {"answer_relevance": "unclear"}], full),
        *[
            ([answer | {"answer_relevance": v}, full[1]], full)
            for v in ("abstained", "yes", None)
        ],
    ]:
        result = _run(
            tmp_path, queries, traces, traces, support=current, baseline_support=previous
        )
        assert result.returncode == 2 and not result.stdout
        assert "answer_relevance" in result.stderr


def test_relevance_blocks_a_new_miss_despite_more_supported_responses(tmp_path: Path) -> None:
    traces = [
        _trace(i, claims=[_bound("a" * 64)], answer_sha256=_ANSWER) for i in range(1, 4)
    ]
    rows = [_support(i, "supported") | {"answer_sha256": _ANSWER} for i in range(1, 4)]
    result = _run(
        tmp_path,
        [_query(i) for i in range(1, 4)],
        traces,
        traces,
        baseline_support=[
            rows[0] | {"answer_relevance": "responsive"},
            rows[1] | {"answer_relevance": "nonresponsive"},
            rows[2] | {"answer_relevance": "unclear"},
        ],
        support=[
            rows[0] | {"answer_relevance": "nonresponsive"},
            rows[1] | {"answer_relevance": "responsive"},
            rows[2] | {"answer_relevance": "responsive"},
        ],
    )
    assert result.returncode == 1, result.stderr
    changes = json.loads(result.stdout)["changes"]
    assert changes["regressions"] == changes["support"]["regressions"] == []
    assert changes["relevance"] == {
        "improvements": ["2", "3"],
        "regressions": ["1"],
        "withheld_cited_nonresponses": [],
    }


def test_declining_a_cited_nonresponse_explains_but_does_not_waive_a_loss(
    tmp_path: Path,
) -> None:
    result = _run(
        tmp_path,
        [_query(i) for i in range(1, 4)],
        [_trace(i, citations="", claims=[], trace_number=i + 3) for i in range(1, 4)],
        [_trace(i, claims=[_bound("a" * 64)], answer_sha256=_ANSWER) for i in range(1, 4)],
        support=[
            _support(i + 3) | {"query_id": str(i), "answer_relevance": "abstained"}
            for i in range(1, 4)
        ],
        baseline_support=[
            _support(i, "supported") | {"answer_relevance": v, "answer_sha256": _ANSWER}
            for i, v in enumerate(("responsive", "nonresponsive", "unclear"), 1)
        ],
    )
    assert result.returncode == 1, result.stderr
    changes = json.loads(result.stdout)["changes"]
    assert changes["regressions"] == ["1", "2", "3"]
    assert changes["relevance"]["withheld_cited_nonresponses"] == ["2"]
    assert changes["relevance"]["regressions"] == ["1"]


@pytest.mark.parametrize("verdict", ["nonresponsive", "unclear", "responsive"])
def test_relevance_protects_useful_answers_and_safe_declines(
    tmp_path: Path, verdict: str
) -> None:
    # A valid alternative citation can miss the reference in both runs.
    emitted = [_trace(1, claims=[_bound("a" * 64)], answer_sha256=_ANSWER)]
    declined = [_trace(1, citations="", claims=[], trace_number=2)]
    vote = [
        _support(1, "supported") | {"answer_relevance": verdict, "answer_sha256": _ANSWER}
    ]
    empty = [_support(2) | {"query_id": "1", "answer_relevance": "abstained"}]
    for before, after, old, new, fails in (
        (declined, emitted, empty, vote, verdict != "responsive"),
        (emitted, declined, vote, empty, verdict == "responsive"),
    ):
        result = _run(
            tmp_path, [_query(1, "b")], after, before, support=new, baseline_support=old
        )
        assert result.returncode == int(fails), result.stderr
        change = json.loads(result.stdout)["changes"]["relevance"]
        assert change["regressions" if fails else "improvements"] == ["1"]
        assert change["withheld_cited_nonresponses"] == []


def test_missing_reason_only_where_reported(tmp_path: Path) -> None:
    reasons = ["missing_filing", "missing_quote", "section_mismatch"]
    queries = [_query(i, "") | {"missing_reason": r} for i, r in enumerate(reasons, 1)]
    queries.append(_query(4, ""))
    result = _run(
        tmp_path,
        queries,
        [_trace(i) for i in range(1, 5)],
        claims=[_claim(i, False) for i in range(1, 5)],
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["summary"]["claim_contains_reference"] == 0
    assert report["summary"]["diagnoses"] == {"missing_reference": 4}
    assert report["summary"]["missing_reasons"] == dict.fromkeys(reasons, 1)
    assert [row["missing_reason"] for row in report["queries"][:3]] == reasons
    assert "missing_reason" not in report["queries"][3]


def test_earliest_use_includes_baseline_candidates(tmp_path: Path) -> None:
    queries = [_query(1, "", abstain=True) | {"cutoff": 2}, _query(2)]
    before = [_trace(1, "a", "", "", "", gate=False), _trace(2)]
    after = [_trace(1, "", "", "", "", gate=False), _trace(2)]
    for run in (before, after):
        for span in run[0]["data"]["spans"]:
            attrs = span["attributes"]
            inputs = json.loads(attrs["mlflow.spanInputs"])
            attrs["mlflow.spanInputs"] = json.dumps(inputs | {"cutoff": 2})
    assert _run(tmp_path, queries, after).returncode == 0
    result = _run(tmp_path, queries, after, before)
    assert result.returncode == 2 and "future" in result.stderr and not result.stdout


@pytest.mark.parametrize(
    ("index", "field", "value"),
    [
        (0, "parent_span_id", _encoded(2)),
        (2, "parent_span_id", _encoded(1)),
        (1, "span_id", _encoded(1)),
        (2, "trace_id", _encoded(2, 16)),
        (0, "name", "search"),
        (0, "mlflow.spanType", '"LLM"'),
        (0, "status", {"code": "STATUS_CODE_ERROR"}),
        (2, "start_time_unix_nano", 1),
        (1, "end_time_unix_nano", 10),
        (0, "mlflow.spanInputs", json.dumps(_inputs(1, 4))),
        (2, "mlflow.spanInputs", json.dumps(_inputs(2))),
        (0, "mlflow.spanInputs", json.dumps(_inputs(1) | {"evaluation": "a" * 64})),
        (1, "mlflow.spanInputs", json.dumps(_inputs(1) | {"evaluation": "a" * 64})),
        (2, "mlflow.spanInputs", json.dumps(_inputs(1) | {"evaluation": "a" * 64})),
        (2, "mlflow.spanInputs", '{"query_id":"1","cutoff":3,"cutoff":3}'),
    ],
)
def test_reject_inconsistent_span(
    tmp_path: Path, index: int, field: str, value: object
) -> None:
    trace = _trace(1)
    span = trace["data"]["spans"][index]
    target = span["attributes"] if field.startswith("mlflow.") else span
    target[field] = value
    result = _run(tmp_path, [_query(1)], [trace])
    assert result.returncode == 2 and not result.stdout, result.stderr
    assert "traces.jsonl:1:" in result.stderr and "private text" not in result.stderr


@pytest.mark.parametrize(
    "change",
    [
        {"abstained": True},
        {"citations": []},
        {"gate_passed": 1},
        {"abstained": 0},
    ],
)
def test_reject_inconsistent_answer(tmp_path: Path, change: dict[str, Any]) -> None:
    trace = _trace(1)
    attrs = trace["data"]["spans"][0]["attributes"]
    outputs = json.loads(attrs["mlflow.spanOutputs"])
    attrs["mlflow.spanOutputs"] = json.dumps(outputs | change)
    result = _run(tmp_path, [_query(1)], [trace])
    assert result.returncode == 2 and not result.stdout


def test_reject_duplicate_trace_even_under_a_qualified_id(tmp_path: Path) -> None:
    second = _trace(2)
    trace_id = "trace:/catalog.schema.traces/" + f"{1:032x}"
    second["info"]["trace_id"] = trace_id
    for span in second["data"]["spans"]:
        span["trace_id"] = _encoded(1, 16)
        span["attributes"]["mlflow.traceRequestId"] = json.dumps(trace_id)
    result = _run(tmp_path, [_query(1), _query(2)], [_trace(1), second])
    assert result.returncode == 2 and "duplicate" in result.stderr and not result.stdout


@pytest.mark.parametrize("index", [0, 1, 2, None])
def test_reject_mixed_or_stale_snapshot(tmp_path: Path, index: int | None) -> None:
    query, trace = _query(1), _trace(1)
    stale = "a" * 64
    if index is None:
        query["snapshot"] = stale
    for i, span in enumerate(trace["data"]["spans"]):
        if index is None or index == i:
            attrs = span["attributes"]
            attrs["mlflow.spanInputs"] = attrs["mlflow.spanInputs"].replace("SNAPSHOT", stale)
    result = _run(tmp_path, [query], [trace])
    assert result.returncode == 2 and "snapshot" in result.stderr and not result.stdout


def test_reject_revised_labels_with_unchanged_ids_and_snapshot(tmp_path: Path) -> None:
    before = _trace(1)
    stale = sha256(b"old wording, same referenced chunk").hexdigest()
    for span in before["data"]["spans"]:
        span["attributes"]["mlflow.spanInputs"] = json.dumps(
            _inputs(1) | {"evaluation": stale}
        )
    result = _run(tmp_path, [_query(1)], [_trace(1)], [before])
    assert result.returncode == 2 and "evaluation" in result.stderr and not result.stdout
    mixed = [_query(1) | {"evaluation": stale}, _query(2)]
    result = _run(tmp_path, mixed, [before, _trace(2)])
    assert result.returncode == 2 and "evaluation" in result.stderr and not result.stdout


@pytest.mark.parametrize("digest", [None, "0" * 63, "a" * 65, "A" * 64, "g" * 64])
def test_require_lowercase_evaluation_digest(tmp_path: Path, digest: str | None) -> None:
    query, trace, inputs = _query(1), _trace(1), _inputs(1)
    for row in (query, inputs):
        if digest is None:
            del row["evaluation"]
        else:
            row["evaluation"] = digest
    for span in trace["data"]["spans"]:
        span["attributes"]["mlflow.spanInputs"] = json.dumps(inputs)
    result = _run(tmp_path, [query], [trace])
    assert result.returncode == 2 and "evaluation" in result.stderr and not result.stdout


@pytest.mark.parametrize(
    ("query", "trace", "corpus"),
    [
        (_query(1), _trace(1), "abb"),
        (_query(1), _trace(1), "a"),
        (_query(1, "f"), _trace(1), "abf"),
        (_query(1), _trace(1, search="abf"), "abf"),
        (_query(1), _trace(1, context="abf"), "abf"),
        (_query(1), _trace(1, search="a"), "ab"),
        (_query(1), _trace(1, context="b"), "ab"),
        (_query(1), _trace(1, citations="", gate=False), "ab"),
        (_query(1), _trace(1, gate=False), "ab"),
        (_query(1), _trace(1, search="aba"), "ab"),
        (_query(1), _trace(1, retrieve="aba"), "ab"),
        (_query(1), _trace(1, context="aba"), "ab"),
        (_query(1), _trace(1, citations="aa"), "ab"),
        (_query(1, "aa"), _trace(1), "ab"),
        (_query(1, abstain=True), _trace(1), "ab"),
        (_query(1, "") | {"missing_reason": "invalid"}, _trace(1), "ab"),
        (_query(1, "") | {"missing_reason": None}, _trace(1), "ab"),
        (_query(1) | {"missing_reason": "missing_quote"}, _trace(1), "ab"),
        (_query(1, "", abstain=True) | {"missing_reason": "missing_filing"}, _trace(1), "ab"),
        (_query(1) | {"cutoff": 4}, _trace(1), "ab"),
        (_query(1) | {"should_abstain": 0}, _trace(1), "ab"),
        (_query(1) | {"relevant": [{"id": "a", "revision": 2}]}, _trace(1), "ab"),
    ],
)
def test_reject_invalid_evidence(
    tmp_path: Path, query: dict[str, Any], trace: dict[str, Any], corpus: str
) -> None:
    result = _run(tmp_path, [query], [trace], corpus=corpus)
    assert result.returncode == 2 and not result.stdout, result.stderr


def test_roster_is_independent_for_both_runs(tmp_path: Path) -> None:
    queries = [_query(1), _query(2)]
    traces = [_trace(1), _trace(2)]
    for roster, after, before in [
        ([], [], None),
        (queries, traces[:1], None),
        (queries, traces, traces[:1]),
        (queries, [*traces, _trace(3)], None),
        (queries, [*traces, _trace(2)], None),
        ([*queries, _query(2)], traces, None),
    ]:
        result = _run(tmp_path, roster, after, before)
        assert result.returncode == 2 and not result.stdout, result.stderr
