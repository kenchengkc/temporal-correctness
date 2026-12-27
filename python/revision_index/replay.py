"""Reconstruct historical retrieval and audit a recorded top-k run."""

from __future__ import annotations

import json
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from typing import NotRequired, TypedDict

from .retrieval import (
    MAX_TICK,
    Status,
    VectorIndex,
    _identity,
    _integer,
    _Record,
    _time,
)


@dataclass(frozen=True, slots=True)
class Query:
    """Use a unique ID for each query instance, including repeated questions."""

    id: str
    cutoff: int
    vector: Iterable[float]
    text: str = ""
    snapshot: str = ""
    relevant: Sequence[str] = ()


@dataclass(frozen=True, slots=True)
class Reference:
    """The exact version returned by the retriever being evaluated."""

    id: str
    revision: int


class Evidence(TypedDict):
    id: str
    revision: str
    available_at: str | None
    score: float | None
    status: Status


class Result(TypedDict):
    id: str
    text: str
    cutoff: str
    snapshot: str
    visible: int
    relevant: list[str]
    eligible: list[str]
    latest: list[Evidence]
    as_of: list[Evidence]
    filtered: list[Evidence]
    observed: NotRequired[list[Evidence]]


class Report(TypedDict):
    schema_version: int
    title: str
    k: int
    dimension: int
    rows: int
    unknown: int
    versions: dict[str, str]
    unix_seconds: bool
    queries: list[Result]


class _Catalog:
    """Independent forward sweep for checking lineage, including deleted IDs."""

    def __init__(self, rows: tuple[_Record, ...]):
        self.records = {(r.id, r.revision): r for r in rows}
        self.changes: dict[str, list[tuple[int, int]]] = {}
        for at, key, rev in sorted(
            (r.at, r.id, r.revision) for r in rows if r.at is not None
        ):
            steps = self.changes.setdefault(key, [])
            if not steps or rev > steps[-1][1]:
                steps.append((at, rev))

    def winner(self, key: str, t: int) -> _Record | None:
        steps = self.changes.get(key)
        if not steps:
            return None
        i = bisect_right(steps, (t, 2**64))
        if i == 0:
            return None
        return self.records[key, steps[i - 1][1]]

    def evidence(self, key: str, revision: int, t: int, score: float | None) -> Evidence:
        row = self.records.get((key, revision))
        at = row.at if row else None
        status: Status
        if row is None or at is None:
            status = "unknown"
        elif at > t:
            status = "future"
        elif row.deleted:
            status = "deleted"
        else:
            current = self.winner(key, t)
            assert current is not None
            if current.deleted:
                status = "deleted"
            elif current.revision != revision:
                status = "superseded"
            else:
                status = "visible"
        # The report is consumed by JavaScript, whose Numbers lose 64-bit precision.
        return Evidence(
            id=key,
            revision=str(revision),
            available_at=str(at) if at is not None else None,
            score=score,
            status=status,
        )


def _validate(q: Query) -> None:
    if not isinstance(q, Query):
        raise TypeError("expected a Query")
    _time(q.cutoff)
    if not isinstance(q.id, str) or not q.id:
        raise ValueError("expected a nonempty query id")
    if not isinstance(q.text, str) or not isinstance(q.snapshot, str):
        raise TypeError("text and snapshot must be strings")
    if isinstance(q.relevant, str) or not isinstance(q.relevant, Sequence):
        raise TypeError("relevant must be a sequence of document ids")
    if any(not isinstance(x, str) or not x for x in q.relevant):
        raise ValueError("invalid relevant document id")
    if len(set(q.relevant)) != len(q.relevant):
        raise ValueError("duplicate relevant document id")


def replay(
    index: VectorIndex,
    queries: Iterable[Query],
    *,
    k: int = 5,
    observed: Mapping[str, Sequence[Reference]] | None = None,
    title: str = "Historical retrieval",
    versions: Mapping[str, str] | None = None,
    unix_seconds: bool = False,
) -> Report:
    """Compare a final snapshot, post-filtering, historical search and optional traces.

    The observed mapping must cover the supplied query IDs exactly. To avoid
    misaligning runs, represent an empty result explicitly with an empty list.
    Reports include IDs, optional query text and scores, never embedding vectors.
    """
    _integer(k, "k", 1, MAX_TICK)
    if not isinstance(title, str) or not title:
        raise ValueError("expected a nonempty title")
    labels = dict(versions) if versions is not None else {}
    if not all(isinstance(key, str) and isinstance(v, str) for key, v in labels.items()):
        raise TypeError("version labels must map strings to strings")
    catalog = _Catalog(index._rows)
    results: list[Result] = []
    seen: set[str] = set()
    counts: dict[int, int] = {}
    for q in queries:
        _validate(q)
        if q.id in seen:
            raise ValueError(f"duplicate query id {q.id!r}")
        seen.add(q.id)
        t = q.cutoff
        vector = list(q.vector)
        now, then = index.search_many([vector, vector], [MAX_TICK, t], k=k)
        latest = [catalog.evidence(h.id, h.revision, t, h.score) for h in now]
        exact = [catalog.evidence(h.id, h.revision, t, h.score) for h in then]
        if t not in counts:
            counts[t] = index.count(t)
        if len(exact) != min(k, counts[t]) or any(h["status"] != "visible" for h in exact):
            raise RuntimeError(f"historical retrieval invariant failed on {q.id!r}")
        result = Result(
            id=q.id,
            text=q.text,
            cutoff=str(t),
            snapshot=q.snapshot or str(t),
            visible=counts[t],
            relevant=list(q.relevant),
            eligible=[
                key
                for key in q.relevant
                if (winner := catalog.winner(key, t)) is not None and not winner.deleted
            ],
            latest=latest,
            as_of=exact,
            filtered=[h for h in latest if h["status"] == "visible"],
        )
        if observed is not None:
            if q.id not in observed:
                raise ValueError(f"missing observed results for {q.id!r}")
            refs = observed[q.id]
            if len(refs) > k:
                raise ValueError(f"more than k observed hits for {q.id!r}")
            if any(not isinstance(ref, Reference) for ref in refs):
                raise TypeError("expected observed Reference objects")
            if len(set(refs)) != len(refs):
                raise ValueError(f"duplicate observed revision for {q.id!r}")
            recorded = []
            for ref in refs:
                _identity(ref.id, ref.revision)
                recorded.append(catalog.evidence(ref.id, ref.revision, t, None))
            result["observed"] = recorded
        results.append(result)
    if not results:
        raise ValueError("expected at least one query")
    if observed is not None and seen != set(observed):
        raise ValueError("unexpected query id in observed run")
    stats = index.stats
    return Report(
        schema_version=1,
        title=title,
        k=k,
        rows=stats["rows"],
        dimension=stats["dimension"],
        unknown=stats["unknown"],
        versions=labels,
        unix_seconds=unix_seconds,
        queries=results,
    )


def summarize(report: Report) -> dict[str, int]:
    """Raw counts with explicit denominators. Invalid or missing evidence earns no credit."""
    rows = report["queries"]
    totals = {
        "queries": len(rows),
        "eligible_queries": sum(bool(q["eligible"]) for q in rows),
        "latest_hits": sum(len(q["latest"]) for q in rows),
        "as_of_hits": sum(len(q["as_of"]) for q in rows),
        "filtered_hits": sum(len(q["filtered"]) for q in rows),
        "latest_queries_with_invalid_hits": sum(
            len(q["latest"]) != len(q["filtered"]) for q in rows
        ),
        "as_of_target_hits": 0,
        "filtered_target_hits": 0,
        "filtered_overlap": 0,
        "latest_changed_rankings": 0,
        "latest_id_overlap": 0,
    }
    totals["latest_invalid"] = totals["latest_hits"] - totals["filtered_hits"]
    if "observed" in rows[0]:
        totals.update(
            observed_hits=0,
            observed_invalid=0,
            observed_unknown=0,
            observed_overlap=0,
            observed_target_hits=0,
        )
    for q in rows:
        target = set(q["eligible"])
        expected = {(h["id"], h["revision"]) for h in q["as_of"]}
        expected_ids = {h["id"] for h in q["as_of"]}
        totals["latest_id_overlap"] += sum(h["id"] in expected_ids for h in q["latest"])
        totals["latest_changed_rankings"] += [
            (h["id"], h["revision"]) for h in q["latest"]
        ] != [(h["id"], h["revision"]) for h in q["as_of"]]
        totals["as_of_target_hits"] += any(h["id"] in target for h in q["as_of"])
        for name, hits in [("filtered", q["filtered"]), ("observed", q.get("observed"))]:
            if hits is None:
                continue
            visible = [h for h in hits if h["status"] == "visible"]
            totals[name + "_overlap"] += sum(
                (h["id"], h["revision"]) in expected for h in visible
            )
            totals[name + "_target_hits"] += any(h["id"] in target for h in visible)
            if name == "observed":
                totals["observed_hits"] += len(hits)
                totals["observed_invalid"] += len(hits) - len(visible)
                totals["observed_unknown"] += sum(h["status"] == "unknown" for h in hits)
    return totals


def render_html(report: Report) -> str:
    """Create one offline HTML file. Keep report data inert inside the script element."""
    raw = json.dumps(report, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    escaped = raw.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    template = files("revision_index").joinpath("report.html").read_text(encoding="utf-8")
    if template.count("__REPORT_JSON__") != 1:
        raise RuntimeError("invalid report template")
    return template.replace("__REPORT_JSON__", escaped)
