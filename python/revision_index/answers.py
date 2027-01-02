"""Trace reviewed evidence from search to citation or abstention.

Score a complete MLflow export against an independent query roster and
immutable corpus. A reviewed citation does not establish answer correctness.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from ._cli import INPUT_ERRORS, _object
from .mlflow import _decode, _documents, _fields, _id, _Span, _text, _trace_data
from .replay import Reference
from .retrieval import _identity, _time

_STAGES = ("search", "retrieve", "context", "citations")


@dataclass(frozen=True, slots=True)
class _Question:
    cutoff: int
    should_abstain: bool
    relevant: frozenset[Reference]
    missing_reason: str | None


class _Result(TypedDict):
    query_id: str
    cutoff: int
    trace_id: str
    gate_passed: bool
    abstained: bool
    first_rank: dict[str, int | None]
    diagnosis: str
    missing_reason: NotRequired[str]
    claim_contains_reference: NotRequired[bool]


def _read(
    path: Path, consume: Callable[[dict[str, Any]], None], *, snapshot: str | None = None
) -> None:
    digest = sha256() if snapshot is not None else None
    with path.open("rb") as file:
        for n, line in enumerate(file, 1):
            if digest is not None:
                digest.update(line)
            if line.strip():
                try:
                    consume(_object(line.decode("utf-8")))
                except KeyError as exc:
                    raise ValueError(f"{path}:{n}: missing {exc.args[0]}") from exc
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{path}:{n}: {exc}") from exc
    if digest is not None and digest.hexdigest() != snapshot:
        raise ValueError(f"{path}: snapshot does not match corpus SHA-256")


def _flag(row: dict[str, Any], key: str) -> bool:
    value = row[key]
    if type(value) is not bool:
        raise ValueError(f"expected a boolean {key}")
    return value


def _reference(row: dict[str, Any]) -> Reference:
    _identity(row["id"], row["revision"])
    return Reference(row["id"], row["revision"])


def _refs(row: dict[str, Any], key: str) -> tuple[Reference, ...]:
    raw = row[key]
    if not isinstance(raw, list):
        raise ValueError(f"expected an array of {key} references")
    return tuple(_reference(_fields(item, key)) for item in raw)


def _questions(path: Path) -> tuple[dict[str, str], dict[str, _Question]]:
    questions: dict[str, _Question] = {}
    digests: dict[str, str] = {}

    def add(row: dict[str, Any]) -> None:
        key = _text(row.get("query_id"), "query_id")
        if key in questions:
            raise ValueError(f"duplicate query {key!r}")
        for name in ("snapshot", "evaluation"):
            digest = _text(row.get(name), name)
            if not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"expected a lowercase SHA-256 digest for {name}")
            if digests.setdefault(name, digest) != digest:
                raise ValueError(f"different {name} digests in query roster")
        abstain = _flag(row, "should_abstain")
        refs = _refs(row, "relevant")
        if abstain and refs:
            raise ValueError("expected abstention cannot have relevant references")
        if len(set(refs)) != len(refs):
            raise ValueError("duplicate relevant reference")
        reason = row.get("missing_reason")
        if "missing_reason" in row:
            if abstain or refs:
                raise ValueError(
                    "missing_reason requires an answerable query without references"
                )
            if reason not in ("missing_filing", "missing_quote", "section_mismatch"):
                raise ValueError("invalid missing_reason")
        questions[key] = _Question(_time(row["cutoff"]), abstain, frozenset(refs), reason)

    _read(path, add)
    if not questions:
        raise ValueError(f"{path}: empty query roster")
    return digests, questions


def _require(needed: dict[Reference, int], refs: Iterable[Reference], cutoff: int) -> None:
    for ref in refs:
        needed[ref] = min(needed.get(ref, cutoff), cutoff)


def _check_corpus(path: Path, snapshot: str, needed: dict[Reference, int]) -> None:
    # A unique, immutable revision must already exist at its earliest use.
    seen: set[str] = set()

    def check(row: dict[str, Any]) -> None:
        ref = _reference(row)
        available = _time(row["available_at"])
        if ref.id in seen:
            raise ValueError(f"duplicate corpus id {ref.id!r}")
        seen.add(ref.id)
        cutoff = needed.pop(ref, None)
        if cutoff is not None and available > cutoff:
            raise ValueError(f"future reference {ref.id!r} at cutoff {cutoff}")

    _read(path, check, snapshot=snapshot)
    if needed:
        ref = min(needed, key=lambda r: (r.id, r.revision))
        raise ValueError(f"{path}: unknown document {ref.id!r} revision {ref.revision}")


def _chain(row: dict[str, Any], digests: dict[str, str]) -> tuple[str, _Span, _Span, _Span]:
    trace_id, spans = _trace_data(row)
    named = {_text(span.get("name"), "span name"): span for span in spans}
    if len(spans) != 3 or named.keys() != {"answer", "retrieve", "search"}:
        raise ValueError("expected exactly one answer, retrieve and search span")
    if named["answer"].get("parent_span_id") is not None:
        raise ValueError("answer must be the root span")
    answer = _decode(named["answer"], trace_id, "CHAIN")
    retrieve = _decode(named["retrieve"], trace_id, "RETRIEVER")
    search = _decode(named["search"], trace_id, "RETRIEVER")
    for name, digest in digests.items():
        if any(span.inputs.get(name) != digest for span in (answer, retrieve, search)):
            raise ValueError(f"span {name} differs from query roster")
    if len({answer.span_id, retrieve.span_id, search.span_id}) != 3:
        raise ValueError("duplicate span id")
    for name, child, parent in (("retrieve", retrieve, answer), ("search", search, retrieve)):
        if _id(named[name], "parent_span_id", 8) != parent.span_id:
            raise ValueError(f"wrong parent for {name}")
        if child.start < parent.start or child.end > parent.end:
            raise ValueError(f"{name} timing outside parent")
        if child.query_id != parent.query_id or child.cutoff != parent.cutoff:
            raise ValueError("query IDs or cutoffs differ between spans")
    return trace_id, answer, retrieve, search


def _diagnosis(
    question: _Question, ranks: dict[str, int | None], gate: bool, abstained: bool
) -> str:
    if question.should_abstain:
        return "intentional_abstention" if abstained else "unexpected_answer"
    if not question.relevant:
        return "missing_reference"
    # Expansion can put reviewed evidence into context even after a retrieval miss.
    if ranks["citations"]:
        return "cited_reference"
    if ranks["context"]:
        return "downstream_abstention" if abstained else "wrong_citation"
    if ranks["retrieve"]:
        return "context_loss" if gate else "gate_rejection"
    return "ranking_loss" if ranks["search"] else "search_miss"


def _run(
    path: Path,
    digests: dict[str, str],
    questions: dict[str, _Question],
    needed: dict[Reference, int],
) -> dict[str, _Result]:
    results: dict[str, _Result] = {}
    traces: set[str] = set()

    def add(row: dict[str, Any]) -> None:
        trace_id, answer, retrieve, search = _chain(row, digests)
        key = answer.query_id
        if key not in questions:
            raise ValueError(f"unexpected query {key!r}")
        if key in results or answer.trace_hex in traces:
            raise ValueError(f"duplicate query or trace for {key!r}")
        traces.add(answer.trace_hex)
        question = questions[key]
        if question.cutoff != answer.cutoff:
            raise ValueError(f"cutoff differs from roster for {key!r}")

        outputs = _fields(answer.outputs, "answer outputs")
        gate, abstained = _flag(outputs, "gate_passed"), _flag(outputs, "abstained")
        stages = {
            "search": _documents(search.outputs),
            "retrieve": _documents(retrieve.outputs),
            "context": _refs(outputs, "context"),
            "citations": _refs(outputs, "citations"),
        }
        if not set(stages["retrieve"]).issubset(stages["search"]):
            raise ValueError("ranked result outside search candidates")
        if not gate and (not abstained or stages["context"]):
            raise ValueError("closed gate requires abstention with no context")
        if abstained and stages["citations"]:
            raise ValueError("abstention cannot include citations")
        if not abstained and not stages["citations"]:
            raise ValueError("emitted answer must have citations")
        if not set(stages["citations"]).issubset(stages["context"]):
            raise ValueError("citation outside generator context")

        ranks: dict[str, int | None] = {}
        for stage, refs in stages.items():
            if len(set(refs)) != len(refs):
                raise ValueError(f"duplicate {stage} reference")
            _require(needed, refs, question.cutoff)
            ranks[stage] = next(
                (i for i, ref in enumerate(refs, 1) if ref in question.relevant), None
            )
        results[key] = _Result(
            query_id=key,
            cutoff=answer.cutoff,
            trace_id=trace_id,
            gate_passed=gate,
            abstained=abstained,
            first_rank=ranks,
            diagnosis=_diagnosis(question, ranks, gate, abstained),
        )
        if question.missing_reason:
            results[key]["missing_reason"] = question.missing_reason

    _read(path, add)
    if missing := questions.keys() - results.keys():
        raise ValueError(f"{path}: missing trace for {min(missing)!r}")
    return results


def _claims(path: Path, results: dict[str, _Result]) -> None:
    def add(row: dict[str, Any]) -> None:
        key = _text(row.get("query_id"), "query_id")
        result = results.get(key)
        if result is None or row["trace_id"] != result["trace_id"]:
            raise ValueError(f"claim assessment does not match trace for {key!r}")
        if "claim_contains_reference" in result:
            raise ValueError(f"duplicate claim assessment for {key!r}")
        matched = _flag(row, "claim_contains_reference")
        if matched and result["diagnosis"] != "cited_reference":
            raise ValueError(f"claim match requires a reviewed citation for {key!r}")
        result["claim_contains_reference"] = matched

    _read(path, add)
    for key, result in results.items():
        if "claim_contains_reference" not in result:
            raise ValueError(f"{path}: missing claim assessment for {key!r}")


def _summary(
    questions: dict[str, _Question], results: dict[str, _Result]
) -> dict[str, object]:
    abstentions = sum(q.should_abstain for q in questions.values())
    summary: dict[str, object] = dict(
        queries=len(results),
        answerable=len(results) - abstentions,
        expected_abstentions=abstentions,
        with_reference=sum(bool(q.relevant) for q in questions.values()),
        diagnoses=Counter(r["diagnosis"] for r in results.values()),
        stage_hits={
            stage: sum(r["first_rank"][stage] is not None for r in results.values())
            for stage in _STAGES
        },
    )
    reasons = Counter(q.missing_reason for q in questions.values() if q.missing_reason)
    if reasons:
        summary["missing_reasons"] = reasons
    flags = [
        r["claim_contains_reference"]
        for r in results.values()
        if "claim_contains_reference" in r
    ]
    if flags:
        summary["claim_contains_reference"] = sum(flags)
    return summary


def _changes(
    before: dict[str, _Result], after: dict[str, _Result], stage: str | None = None
) -> dict[str, list[str]]:
    def passed(result: _Result) -> bool:
        if stage == "claims":
            return result["claim_contains_reference"]
        if stage is not None:
            return result["first_rank"][stage] is not None
        return result["diagnosis"] in {"cited_reference", "intentional_abstention"}

    old = {key for key, result in before.items() if passed(result)}
    new = {key for key, result in after.items() if passed(result)}
    return {"improvements": sorted(new - old), "regressions": sorted(old - new)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--corpus", type=Path, required=True, help="immutable snapshot JSONL")
    parser.add_argument("--queries", type=Path, required=True, help="reviewed roster JSONL")
    parser.add_argument(
        "--traces", type=Path, required=True, help="MLflow Trace.to_json lines"
    )
    parser.add_argument(
        "--baseline", type=Path, help="earlier MLflow export for the same roster"
    )
    parser.add_argument("--claims", type=Path, help="claim assessments for --traces (JSONL)")
    parser.add_argument(
        "--baseline-claims", type=Path, help="claim assessments for --baseline (JSONL)"
    )
    args = parser.parse_args()
    if args.baseline_claims and not args.baseline:
        parser.error("--baseline-claims requires --baseline")
    if args.baseline and bool(args.claims) != bool(args.baseline_claims):
        parser.error("supply both --claims and --baseline-claims or neither")
    try:
        digests, questions = _questions(args.queries)
        needed: dict[Reference, int] = {}
        for q in questions.values():
            _require(needed, q.relevant, q.cutoff)
        after = _run(args.traces, digests, questions, needed)
        before = _run(args.baseline, digests, questions, needed) if args.baseline else None
        if args.claims:
            _claims(args.claims, after)
            if before is not None:
                _claims(args.baseline_claims, before)
        _check_corpus(args.corpus, digests["snapshot"], needed)
    except INPUT_ERRORS as exc:
        parser.error(str(exc))

    report: dict[str, object] = {
        **digests,
        "summary": _summary(questions, after),
        "queries": [after[key] for key in sorted(after)],
    }
    failed = False
    if before is not None:
        overall = _changes(before, after)
        failed = bool(overall["regressions"])
        report["baseline"] = _summary(questions, before)
        changes: dict[str, object] = dict(
            **overall,
            stages={stage: _changes(before, after, stage) for stage in _STAGES},
        )
        if args.claims:
            claims = _changes(before, after, "claims")
            changes["claims"] = claims
            failed = failed or bool(claims["regressions"])
        report["changes"] = changes
    print(json.dumps(report, sort_keys=True))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
