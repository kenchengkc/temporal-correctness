"""Read local MLflow Trace.to_json() exports without importing the tracking SDK."""

from __future__ import annotations

import json
import sqlite3
from base64 import b64decode
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._cli import _object, _unique
from .replay import RecordedSpan, Reference
from .retrieval import MAX_TICK, _identity, _integer, _time


@dataclass(frozen=True, slots=True)
class MLflowRun:
    """Selected spans keyed by query instance. Valid inside the open_run context."""

    observed: Mapping[str, RecordedSpan]
    candidates: Mapping[str, RecordedSpan] | None


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"expected a nonempty {label}")
    return value


def _fields(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"expected a {label} object")
    return value


def _id(span: dict[str, Any], key: str, width: int) -> str:
    raw = b64decode(_text(span.get(key), key), validate=True)
    if len(raw) != width or not any(raw):
        raise ValueError(f"invalid {key}")
    return raw.hex()


def _attribute(attrs: dict[str, Any], name: str) -> Any:
    # MLflow serializes each attribute separately, including string values.
    key = f"mlflow.{name}"
    raw = _text(attrs.get(key), key)
    try:
        return json.loads(raw, object_pairs_hook=_unique)
    except ValueError as exc:
        raise ValueError(f"invalid JSON in {key}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class _Span:
    query_id: str
    cutoff: int
    inputs: dict[str, Any]
    trace_hex: str
    span_id: str
    start: int
    end: int
    outputs: object


def _decode(span: dict[str, Any], trace_id: str, kind: str) -> _Span:
    if _fields(span.get("status"), "status").get("code") != "STATUS_CODE_OK":
        raise ValueError("expected a successful span")
    attrs = _fields(span.get("attributes"), "span attributes")
    if _attribute(attrs, "spanType") != kind:
        raise ValueError(f"selected span must have type {kind}")
    raw_id = _id(span, "trace_id", 16)
    if trace_id.startswith("trace:/"):
        location, _, suffix = trace_id.removeprefix("trace:/").partition("/")
        matches = bool(location) and suffix == raw_id
    else:
        matches = trace_id == "tr-" + raw_id
    if not matches or _attribute(attrs, "traceRequestId") != trace_id:
        raise ValueError("span and trace IDs differ")
    start = _integer(span["start_time_unix_nano"], "start time", 0, MAX_TICK)
    end = _integer(span["end_time_unix_nano"], "end time", start, MAX_TICK)
    inputs = _fields(_attribute(attrs, "spanInputs"), "span inputs")
    key = _text(inputs.get("query_id"), "query_id")
    cutoff = _time(inputs["cutoff"])
    return _Span(
        key,
        cutoff,
        inputs,
        raw_id,
        _id(span, "span_id", 8),
        start,
        end,
        _attribute(attrs, "spanOutputs"),
    )


def _documents(outputs: object) -> tuple[Reference, ...]:
    if not isinstance(outputs, list):
        raise ValueError("expected a list of documents in mlflow.spanOutputs")
    hits = []
    for doc in outputs:
        item = _fields(doc, "document")
        doc_id = _text(item.get("id"), "document id")
        revision = _fields(item.get("metadata"), "document metadata")["revision"]
        _identity(doc_id, revision)
        hits.append(Reference(doc_id, revision))
    return tuple(hits)


class _Spans(Mapping[str, RecordedSpan]):
    def __init__(self, db: sqlite3.Connection, name: str):
        self.db = db
        self.name = name

    def __getitem__(self, key: str) -> RecordedSpan:
        row = self.db.execute(
            "SELECT cutoff, hits, trace, span, duration FROM calls WHERE name=? AND query=?",
            (self.name, key),
        ).fetchone()
        if row is None:
            raise KeyError(key)
        cutoff, raw, trace, span, duration = row
        hits = tuple(Reference(doc, rev) for doc, rev in json.loads(raw))
        return RecordedSpan(key, cutoff, hits, trace, span, duration)

    def __iter__(self) -> Iterator[str]:
        for (key,) in self.db.execute("SELECT query FROM calls WHERE name=?", (self.name,)):
            yield key

    def __len__(self) -> int:
        (count,) = self.db.execute(
            "SELECT COUNT(*) FROM calls WHERE name=?", (self.name,)
        ).fetchone()
        return int(count)


def _trace_data(row: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    info = _fields(row.get("info"), "trace info")
    trace_id = _text(info.get("trace_id"), "trace_id")
    if info.get("state") != "OK":
        raise ValueError("expected a successful trace")
    spans = _fields(row.get("data"), "trace data").get("spans")
    if not isinstance(spans, list) or not spans:
        raise ValueError("trace has no spans")
    return trace_id, [_fields(item, "span") for item in spans]


def _insert_trace(db: sqlite3.Connection, row: dict[str, Any], names: set[str]) -> None:
    trace_id, spans = _trace_data(row)
    found: dict[str, dict[str, int]] = {name: {} for name in names}
    for span in spans:
        name = _text(span.get("name"), "span name")
        if name not in names:
            continue
        call = _decode(span, trace_id, "RETRIEVER")
        hits = json.dumps(
            [(h.id, h.revision) for h in _documents(call.outputs)], separators=(",", ":")
        )
        try:
            db.execute(
                "INSERT INTO calls VALUES (?,?,?,?,?,?,?)",
                (
                    name,
                    call.query_id,
                    call.cutoff,
                    hits,
                    trace_id,
                    call.span_id,
                    call.end - call.start,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("duplicate query or duplicate span in MLflow export") from exc
        found[name][call.query_id] = call.cutoff
    for name, ids in found.items():
        if not ids:
            raise ValueError(f"trace has no span named {name!r}")
    first = next(iter(found.values()))
    if any(calls != first for calls in found.values()):
        raise ValueError("candidate and observed query IDs or cutoffs differ in trace")


@contextmanager
def open_run(
    path: Path,
    *,
    retriever: str,
    candidate_span: str | None = None,
    allow_empty: bool = False,
) -> Iterator[MLflowRun]:
    """Index unordered MLflow 3 trace JSONL for replay, retaining no prompts or passages.

    Select exact span names. Each retrieval must log query_id and cutoff in its
    inputs and return documents with stable id and metadata.revision. An empty
    output array is valid. Missing spans and failed calls are errors.
    Set allow_empty to measure coverage when the input file has no traces.
    """
    names = {_text(retriever, "retriever name")}
    if candidate_span is not None:
        if candidate_span == retriever:
            raise ValueError("candidate and observed span names must differ")
        names.add(_text(candidate_span, "candidate span name"))
    with closing(sqlite3.connect("")) as db:
        db.execute("PRAGMA cache_size=-2048")
        db.execute(
            "CREATE TABLE calls(name TEXT, query TEXT, cutoff INTEGER, hits TEXT, "
            "trace TEXT, span TEXT, duration INTEGER, PRIMARY KEY(name,query), "
            "UNIQUE(trace,span)) WITHOUT ROWID"
        )
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if line.strip():
                    try:
                        _insert_trace(db, _object(line), names)
                    except KeyError as exc:
                        raise ValueError(f"{path}:{n}: missing {exc.args[0]}") from exc
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"{path}:{n}: {exc}") from exc
        observed = _Spans(db, retriever)
        if not allow_empty and not observed:
            raise ValueError("empty MLflow export")
        candidates = _Spans(db, candidate_span) if candidate_span else None
        yield MLflowRun(observed, candidates)
