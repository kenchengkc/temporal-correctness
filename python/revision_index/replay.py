"""Reconstruct historical retrieval and audit a recorded top-k run."""

from __future__ import annotations

import json
import sqlite3
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.resources import files
from itertools import islice
from typing import Literal, NotRequired, TypedDict

from ._native import finite_vector
from ._stages import Outcome, Repair, _diagnose, _ReadyTimes
from ._stages import Readiness as Readiness
from ._stages import backfill as backfill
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


@dataclass(frozen=True, slots=True)
class RecordedSpan:
    """A retrieval call with an explicit historical cutoff and a separate wall clock."""

    query_id: str
    cutoff: int
    hits: tuple[Reference, ...]
    trace_id: str
    span_id: str
    duration_ns: int

    def info(self) -> SpanInfo:
        """Return the identifiers and exact elapsed time for a JSON report."""
        _integer(self.duration_ns, "span duration", 0, MAX_TICK)
        return SpanInfo(
            trace_id=self.trace_id, span_id=self.span_id, duration_ns=str(self.duration_ns)
        )


class SpanInfo(TypedDict):
    trace_id: str
    span_id: str
    duration_ns: str


Run = Mapping[str, Sequence[Reference] | RecordedSpan]


class Evidence(TypedDict):
    id: str
    revision: str
    available_at: str | None
    score: float | None
    status: Status
    outcome: NotRequired[Outcome]
    ready_at: NotRequired[str | None]
    candidate_rank: NotRequired[int | None]


class Result(TypedDict):
    id: str
    text: str
    cutoff: str
    snapshot: str
    visible: NotRequired[int]
    relevant: list[str]
    eligible: list[str]
    latest: list[Evidence]
    as_of: NotRequired[list[Evidence]]
    searchable: NotRequired[list[Evidence]]
    filtered: list[Evidence]
    observed: NotRequired[list[Evidence]]
    span: NotRequired[SpanInfo]
    candidate_span: NotRequired[SpanInfo]
    stages: NotRequired[dict[str, int]]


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
    backfill: NotRequired[list[Repair]]


class _Catalog:
    """Independent forward sweep for checking lineage, including deleted IDs."""

    def __init__(self, index: VectorIndex | DiskIndex):
        self.disk = index if isinstance(index, DiskIndex) else None
        if self.disk is not None:
            # The same revisions occur in rankings, traces and readiness checks.
            # Keep these lookups local to this replay of an immutable archive.
            self._record = lru_cache(maxsize=512)(self.disk._record)
            self._winner = lru_cache(maxsize=512)(self.disk._winner)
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
            return self._winner(key, t)
        steps = self.changes.get(key)
        if not steps:
            return None
        i = bisect_right(steps, (t, 2**64))
        if i == 0:
            return None
        return self.records[key, steps[i - 1][1]]

    def record(self, key: str, revision: int) -> _Record | None:
        if self.disk is not None:
            return self._record(key, revision)
        return self.records.get((key, revision))

    def published_vectors(self) -> int:
        if self.disk is not None:
            return self.disk._published_vectors()
        return sum(r.at is not None and not r.deleted for r in self.records.values())

    def evidence(self, key: str, revision: int, t: int, score: float | None) -> Evidence:
        row = self.record(key, revision)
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


def _query_row(q: Query, catalog: _Catalog) -> Result:
    """Resolve live labels at this cutoff independently of any vector ranking."""
    return Result(
        id=q.id,
        text=q.text,
        cutoff=str(q.cutoff),
        snapshot=q.snapshot or str(q.cutoff),
        relevant=list(q.relevant),
        eligible=[
            key
            for key in q.relevant
            if (winner := catalog.winner(key, q.cutoff)) is not None and not winner.deleted
        ],
        latest=[],
        filtered=[],
    )


def _result(
    q: Query,
    now: list[Hit],
    then: list[Hit],
    searchable: list[Hit] | None,
    visible: int,
    k: int,
    catalog: _Catalog,
) -> Result:
    t = q.cutoff
    latest = [catalog.evidence(h.id, h.revision, t, h.score) for h in now]

    def targets(hits: list[Hit]) -> list[Evidence]:
        # A corrupt archive must not earn credit twice for the same hit.
        rows = [catalog.evidence(h.id, h.revision, t, h.score) for h in hits]
        if len({h.id for h in hits}) != len(hits) or any(
            h["status"] != "visible" for h in rows
        ):
            raise ArchiveError(f"retrieval invariant failed on {q.id!r}")
        return rows

    if len(then) != min(k, visible):
        raise ArchiveError(f"historical retrieval invariant failed on {q.id!r}")
    result = _query_row(q, catalog)
    result["visible"] = visible
    result["latest"] = latest
    result["filtered"] = [h for h in latest if h["status"] == "visible"]
    result["as_of"] = targets(then)
    if searchable is not None:
        result["searchable"] = targets(searchable)
    return result


def _trace(
    row: Result,
    catalog: _Catalog,
    run: Run,
    name: str,
    limit: int | None = None,
) -> list[Evidence]:
    # A defaultdict must not turn a missing query into a valid empty run.
    key = row["id"]
    refs = run.get(key)
    if refs is None:
        raise ValueError(f"missing {name} results for {key!r}")
    if isinstance(refs, RecordedSpan):
        if refs.query_id != key or _time(refs.cutoff) != int(row["cutoff"]):
            raise ValueError(f"{name} span query id or cutoff mismatch for {key!r}")
        info = refs.info()
        if name == "observed":
            row["span"] = info
        else:
            if "span" in row and row["span"]["trace_id"] != info["trace_id"]:
                raise ValueError(f"candidate and observed traces differ for {key!r}")
            if "span" in row and row["span"]["span_id"] == info["span_id"]:
                raise ValueError(f"candidate and observed spans must differ for {key!r}")
            row["candidate_span"] = info
        refs = refs.hits
    if isinstance(refs, (str, bytes)) or not isinstance(refs, Sequence):
        raise TypeError(f"expected a sequence of {name} hits")
    if limit is not None and len(refs) > limit:
        raise ValueError(f"more than k {name} hits for {key!r}")
    seen: set[tuple[str, int]] = set()
    recorded = []
    for ref in refs:
        if not isinstance(ref, Reference):
            raise TypeError(f"expected {name} Reference objects")
        _identity(ref.id, ref.revision)
        pair = ref.id, ref.revision
        if pair in seen:
            raise ValueError(f"duplicate {name} revision for {key!r}")
        seen.add(pair)
        recorded.append(catalog.evidence(ref.id, ref.revision, int(row["cutoff"]), None))
    return recorded


def _batch(
    index: VectorIndex | DiskIndex,
    catalog: _Catalog,
    group: list[tuple[Query, bytes]],
    k: int,
    readiness: _ReadyTimes | None,
    *,
    include_latest: bool,
) -> Iterator[Result]:
    # One question may be asked at many snapshots. A query of the final
    # corpus only needs scoring once per distinct vector in this batch.
    probes = dict.fromkeys((q.cutoff, v) for q, v in group)
    if include_latest:
        probes.update(dict.fromkeys((MAX_TICK, v) for _, v in group))
    ticks = [t for t, _ in probes]
    packed = [v for _, v in probes]
    matches: list[tuple[int, list[Hit], list[Hit] | None]]
    if isinstance(index, DiskIndex):
        matches = index._scan(packed, ticks, k, readiness)
    else:
        counts = {t: index.count(t) for t in set(ticks)}
        if readiness is None:
            rankings = index._packed_search(packed, ticks, k)
            matches = [
                (counts[t], hits, None) for t, hits in zip(ticks, rankings, strict=True)
            ]
        else:
            assert readiness.native is not None
            paired = index._native.search_with_readiness(packed, ticks, k, readiness.native)
            matches = [
                (counts[t], index._hits(hits), index._hits(ready))
                for t, (hits, ready) in zip(ticks, paired, strict=True)
            ]
    answers = dict(zip(probes, matches, strict=True))
    for q, vec in group:
        latest = answers[MAX_TICK, vec][1] if include_latest else []
        n, exact, searchable = answers[q.cutoff, vec]
        yield _result(q, latest, exact, searchable, n, k, catalog)


def _references(
    index: VectorIndex | DiskIndex,
    queries: Iterable[Query],
    k: int,
    batch_size: int,
    readiness: Iterable[Readiness] | None,
    *,
    mode: Literal["replay", "compare", "judged"],
) -> Iterator[tuple[Result, _Catalog, _ReadyTimes | None]]:
    """Validate the roster and build only the rankings requested by the caller."""
    _integer(k, "k", 1, MAX_TICK)
    _integer(batch_size, "batch_size", 1, MAX_TICK)
    catalog = _Catalog(index)
    with closing(sqlite3.connect("")) as ledger:
        ledger.execute("PRAGMA cache_size=-2048")
        ledger.execute("CREATE TABLE seen (key TEXT PRIMARY KEY) WITHOUT ROWID")

        ready = _ReadyTimes(ledger, catalog, readiness) if readiness is not None else None
        dimension = index.stats["dimension"]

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
        empty = True
        while group := list(islice(items, batch_size)):
            empty = False
            if mode == "judged":
                # A full comparison validates these buffers inside the native scorer.
                for q, vector in group:
                    if len(vector) != 4 * dimension:
                        raise ValueError(f"expected dimension {dimension} for {q.id!r}")
                    if not finite_vector(vector):
                        raise ValueError(f"non-finite query vector for {q.id!r}")
                    yield _query_row(q, catalog), catalog, ready
                continue
            for row in _batch(
                index, catalog, group, k, ready, include_latest=mode == "replay"
            ):
                yield row, catalog, ready
        if empty:
            raise ValueError("expected at least one query")


def _attach_run(
    row: Result,
    catalog: _Catalog,
    ready: _ReadyTimes | None,
    observed: Run | None,
    candidates: Run | None,
    k: int,
) -> list[Evidence] | None:
    if observed is not None:
        row["observed"] = _trace(row, catalog, observed, "observed", k)
    pool = None if candidates is None else _trace(row, catalog, candidates, "candidate")
    if ready is not None or candidates is not None:
        _diagnose(row, ready, pool)
    return pool


def _check_coverage(n: int, observed: Run | None, candidates: Run | None) -> None:
    if observed is not None and len(observed) != n:
        raise ValueError("unexpected query id in observed run")
    if candidates is not None and len(candidates) != n:
        raise ValueError("unexpected query id in candidate run")


def iter_replay(
    index: VectorIndex | DiskIndex,
    queries: Iterable[Query],
    *,
    k: int = 5,
    batch_size: int = 128,
    observed: Run | None = None,
    readiness: Iterable[Readiness] | None = None,
    candidates: Run | None = None,
) -> Iterator[Result]:
    """Yield query results in order. Exhaust the iterator to validate all inputs.

    An on-disk temporary table tracks query ID uniqueness across batches.
    The caller owns the observed mapping and any results it chooses to retain.
    """
    if candidates is not None and observed is None:
        raise ValueError("candidate results require an observed run")
    n = 0
    for row, catalog, ready in _references(
        index, queries, k, batch_size, readiness, mode="replay"
    ):
        _attach_run(row, catalog, ready, observed, candidates, k)
        n += 1
        yield row
    _check_coverage(n, observed, candidates)


def replay(
    index: VectorIndex | DiskIndex,
    queries: Iterable[Query],
    *,
    k: int = 5,
    batch_size: int = 128,
    observed: Run | None = None,
    readiness: Iterable[Readiness] | None = None,
    candidates: Run | None = None,
    title: str = "Historical retrieval",
    versions: Mapping[str, str] | None = None,
    unix_seconds: bool = False,
) -> Report:
    """Compare a final snapshot, post-filtering, historical search and optional traces.

    The observed mapping must cover the supplied query IDs exactly. To avoid
    misaligning runs, represent an empty result explicitly with an empty list.
    Readiness covers each published, non-deleted input row exactly once.
    With readiness, searchable ranks the best available alternatives even
    if every published hit is still pending. A candidate pool must include
    every observed hit for that query.
    Reports include IDs, optional query text and scores, never embedding vectors.
    """
    _integer(k, "k", 1, MAX_TICK)
    labels = _labels(title, versions)
    results = list(
        iter_replay(
            index,
            queries,
            k=k,
            batch_size=batch_size,
            observed=observed,
            readiness=readiness,
            candidates=candidates,
        )
    )
    stats = index.stats
    report = Report(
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
    if readiness is not None:
        report["backfill"] = list(backfill(results))
    return report


def summarize(report: Report) -> dict[str, int]:
    """Raw counts with explicit denominators. Invalid or missing evidence earns no credit."""
    return summarize_results(report["queries"])


def summarize_results(rows: Iterable[Result]) -> dict[str, int]:
    """Accumulate the same counts from a stream, retaining one result at a time."""
    it = iter(rows)
    first = next(it, None)
    if first is None:
        raise ValueError("expected at least one result")
    totals = _empty_counts(first)
    _accumulate(totals, first)
    for row in it:
        _accumulate(totals, row)
    return totals


def _empty_counts(row: Result) -> dict[str, int]:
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
    if "stages" in row:
        totals.update(dict.fromkeys(row["stages"], 0))
    if "observed" in row:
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
    stages = q.get("stages", {})
    if (
        ("ready_hits" in totals) != ("ready_hits" in stages)
        or ("candidate_hits" in totals) != ("candidate_hits" in stages)
        or ("searchable_hits" in totals) != ("searchable_hits" in stages)
    ):
        raise ValueError("inconsistent diagnostic coverage")
    for name, count in stages.items():
        totals[name] += count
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
    return _render(report, "report.html", "__REPORT_JSON__")


def _render(report: object, filename: str, marker: str) -> str:
    raw = json.dumps(report, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    escaped = raw.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    template = files("revision_index").joinpath(filename).read_text(encoding="utf-8")
    if template.count(marker) != 1:
        raise RuntimeError("invalid report template")
    return template.replace(marker, escaped)


def _labels(title: str, versions: Mapping[str, str] | None) -> dict[str, str]:
    if not isinstance(title, str) or not title:
        raise ValueError("expected a nonempty title")
    labels = dict(versions) if versions is not None else {}
    if not all(isinstance(key, str) and isinstance(v, str) for key, v in labels.items()):
        raise TypeError("version labels must map strings to strings")
    return labels
