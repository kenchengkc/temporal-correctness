"""Reconstruct historical retrieval and audit a recorded top-k run."""

from __future__ import annotations

import json
import sqlite3
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from importlib.resources import files
from itertools import islice
from typing import NotRequired, TypedDict

from .disk import ArchiveError, DiskIndex
from .retrieval import (
    MAX_TICK,
    Hit,
    Status,
    VectorIndex,
    _coordinates,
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

    def __init__(self, index: VectorIndex | DiskIndex):
        self.disk = index if isinstance(index, DiskIndex) else None
        rows = index._rows if isinstance(index, VectorIndex) else ()
        self.records = {(r.id, r.revision): r for r in rows}
        self.changes: dict[str, list[tuple[int, int]]] = {}
        for at, key, rev in sorted(
            (r.at, r.id, r.revision) for r in rows if r.at is not None
        ):
            steps = self.changes.setdefault(key, [])
            if not steps or rev > steps[-1][1]:
                steps.append((at, rev))

    def winner(self, key: str, t: int) -> _Record | None:
        if self.disk is not None:
            return self.disk._winner(key, t)
        steps = self.changes.get(key)
        if not steps:
            return None
        i = bisect_right(steps, (t, 2**64))
        if i == 0:
            return None
        return self.records[key, steps[i - 1][1]]

    def evidence(self, key: str, revision: int, t: int, score: float | None) -> Evidence:
        row = (
            self.records.get((key, revision))
            if self.disk is None
            else self.disk._record(key, revision)
        )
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
            if current is None:
                raise ArchiveError(f"missing visibility window for {key!r}")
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
    for key in q.relevant:
        key.encode("utf-8")
    if len(set(q.relevant)) != len(q.relevant):
        raise ValueError("duplicate relevant document id")


def _result(
    q: Query,
    now: list[Hit],
    then: list[Hit],
    visible: int,
    k: int,
    catalog: _Catalog,
    observed: Mapping[str, Sequence[Reference]] | None,
) -> Result:
    t = q.cutoff
    latest = [catalog.evidence(h.id, h.revision, t, h.score) for h in now]
    exact = [catalog.evidence(h.id, h.revision, t, h.score) for h in then]
    if len(exact) != min(k, visible) or any(h["status"] != "visible" for h in exact):
        raise ArchiveError(f"historical retrieval invariant failed on {q.id!r}")
    result = Result(
        id=q.id,
        text=q.text,
        cutoff=str(t),
        snapshot=q.snapshot or str(t),
        visible=visible,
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
        # A defaultdict must not turn a missing query into a valid empty run.
        refs = observed.get(q.id)
        if refs is None:
            raise ValueError(f"missing observed results for {q.id!r}")
        if isinstance(refs, (str, bytes)) or not isinstance(refs, Sequence):
            raise TypeError("expected a sequence of observed hits")
        if len(refs) > k:
            raise ValueError(f"more than k observed hits for {q.id!r}")
        seen: set[tuple[str, int]] = set()
        recorded = []
        for ref in refs:
            if not isinstance(ref, Reference):
                raise TypeError("expected observed Reference objects")
            _identity(ref.id, ref.revision)
            pair = ref.id, ref.revision
            if pair in seen:
                raise ValueError(f"duplicate observed revision for {q.id!r}")
            seen.add(pair)
            recorded.append(catalog.evidence(ref.id, ref.revision, t, None))
        result["observed"] = recorded
    return result


def _batch(
    index: VectorIndex | DiskIndex,
    catalog: _Catalog,
    group: list[tuple[Query, bytes]],
    k: int,
    observed: Mapping[str, Sequence[Reference]] | None,
) -> Iterator[Result]:
    # One question may be asked at many snapshots. A query of the final
    # corpus only needs scoring once per distinct vector in this batch.
    probes = dict.fromkeys((t, v) for q, v in group for t in (MAX_TICK, q.cutoff))
    ticks = [t for t, _ in probes]
    packed = [v for _, v in probes]
    if isinstance(index, DiskIndex):
        matches = index._scan(packed, ticks, k)
    else:
        counts = {t: index.count(t) for t in set(ticks)}
        rankings = index._packed_search(packed, ticks, k)
        matches = [(counts[t], hits) for t, hits in zip(ticks, rankings, strict=True)]
    answers = dict(zip(probes, matches, strict=True))
    for q, vec in group:
        _, latest = answers[MAX_TICK, vec]
        n, exact = answers[q.cutoff, vec]
        yield _result(q, latest, exact, n, k, catalog, observed)


def iter_replay(
    index: VectorIndex | DiskIndex,
    queries: Iterable[Query],
    *,
    k: int = 5,
    batch_size: int = 128,
    observed: Mapping[str, Sequence[Reference]] | None = None,
) -> Iterator[Result]:
    """Yield query results in order. Exhaust the iterator to validate all inputs.

    An on-disk temporary table tracks query ID uniqueness across batches.
    The caller owns the observed mapping and any results it chooses to retain.
    """
    _integer(k, "k", 1, MAX_TICK)
    _integer(batch_size, "batch_size", 1, MAX_TICK)
    catalog = _Catalog(index)
    with closing(sqlite3.connect("")) as ledger:
        ledger.execute("PRAGMA cache_size=-2048")
        ledger.execute("CREATE TABLE seen (key TEXT PRIMARY KEY) WITHOUT ROWID")

        def prepare() -> Iterator[tuple[Query, bytes]]:
            for q in queries:
                _validate(q)
                try:
                    ledger.execute("INSERT INTO seen VALUES (?)", (q.id,))
                except sqlite3.IntegrityError as e:
                    raise ValueError(f"duplicate query id {q.id!r}") from e
                yield (
                    replace(q, vector=(), relevant=tuple(q.relevant)),
                    _coordinates(q.vector),
                )

        items = prepare()
        n = 0
        while group := list(islice(items, batch_size)):
            n += len(group)
            yield from _batch(index, catalog, group, k, observed)
        if n == 0:
            raise ValueError("expected at least one query")
        if observed is not None and len(observed) != n:
            raise ValueError("unexpected query id in observed run")


def replay(
    index: VectorIndex | DiskIndex,
    queries: Iterable[Query],
    *,
    k: int = 5,
    batch_size: int = 128,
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
    labels = _labels(title, versions)
    results = list(iter_replay(index, queries, k=k, batch_size=batch_size, observed=observed))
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
    return summarize_results(report["queries"])


def summarize_results(rows: Iterable[Result]) -> dict[str, int]:
    """Accumulate the same counts from a stream, retaining one result at a time."""
    it = iter(rows)
    first = next(it, None)
    if first is None:
        raise ValueError("expected at least one result")
    totals = _empty_counts("observed" in first)
    _accumulate(totals, first)
    for row in it:
        _accumulate(totals, row)
    return totals


def _empty_counts(observed: bool) -> dict[str, int]:
    totals = dict.fromkeys(
        (
            "queries",
            "eligible_queries",
            "latest_hits",
            "as_of_hits",
            "filtered_hits",
            "latest_queries_with_invalid_hits",
            "as_of_target_hits",
            "filtered_target_hits",
            "filtered_overlap",
            "latest_changed_rankings",
            "latest_id_overlap",
            "latest_invalid",
        ),
        0,
    )
    if observed:
        totals.update(
            observed_hits=0,
            observed_invalid=0,
            observed_unknown=0,
            observed_overlap=0,
            observed_target_hits=0,
        )
    return totals


def _accumulate(totals: dict[str, int], q: Result) -> None:
    if ("observed" in q) != ("observed_hits" in totals):
        raise ValueError("inconsistent observed trace coverage")
    totals["queries"] += 1
    totals["eligible_queries"] += bool(q["eligible"])
    totals["latest_hits"] += len(q["latest"])
    totals["as_of_hits"] += len(q["as_of"])
    totals["filtered_hits"] += len(q["filtered"])
    invalid = len(q["latest"]) - len(q["filtered"])
    totals["latest_invalid"] += invalid
    totals["latest_queries_with_invalid_hits"] += invalid > 0
    target = set(q["eligible"])
    expected = {(h["id"], h["revision"]) for h in q["as_of"]}
    expected_ids = {h["id"] for h in q["as_of"]}
    totals["latest_id_overlap"] += sum(h["id"] in expected_ids for h in q["latest"])
    totals["latest_changed_rankings"] += [(h["id"], h["revision"]) for h in q["latest"]] != [
        (h["id"], h["revision"]) for h in q["as_of"]
    ]
    totals["as_of_target_hits"] += any(h["id"] in target for h in q["as_of"])
    for name, hits in [("filtered", q["filtered"]), ("observed", q.get("observed"))]:
        if hits is None:
            continue
        visible = [h for h in hits if h["status"] == "visible"]
        totals[name + "_overlap"] += len(
            expected.intersection((h["id"], h["revision"]) for h in visible)
        )
        totals[name + "_target_hits"] += any(h["id"] in target for h in visible)
        if name == "observed":
            totals["observed_hits"] += len(hits)
            totals["observed_invalid"] += len(hits) - len(visible)
            totals["observed_unknown"] += sum(h["status"] == "unknown" for h in hits)


def render_html(report: Report) -> str:
    """Create one offline HTML file. Keep report data inert inside the script element."""
    raw = json.dumps(report, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    escaped = raw.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    template = files("revision_index").joinpath("report.html").read_text(encoding="utf-8")
    if template.count("__REPORT_JSON__") != 1:
        raise RuntimeError("invalid report template")
    return template.replace("__REPORT_JSON__", escaped)


def _labels(title: str, versions: Mapping[str, str] | None) -> dict[str, str]:
    if not isinstance(title, str) or not title:
        raise ValueError("expected a nonempty title")
    labels = dict(versions) if versions is not None else {}
    if not all(isinstance(key, str) and isinstance(v, str) for key, v in labels.items()):
        raise TypeError("version labels must map strings to strings")
    return labels
