"""Eager Polars adapter. Importing revision_index itself requires no Polars."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import polars as pl

from . import Unit, _check_unit
from ._native import Native
from .compare import Change
from .replay import Result, SpanInfo, summarize_results

_KEYS = ("entity", "event_id", "revision")
_DATA = ("event_time", "available_at", "value", "deleted")
_REQUIRED = _KEYS + _DATA
_SPAN_SCHEMA = {
    "trace_id": pl.String,
    "span_id": pl.String,
    "duration_ns": pl.Int64,
    "candidate_span_id": pl.String,
    "candidate_duration_ns": pl.Int64,
}


def _span_fields(span: SpanInfo | None, pool: SpanInfo | None) -> dict[str, str | int | None]:
    source = span or pool
    return {
        "trace_id": source["trace_id"] if source else None,
        "span_id": span["span_id"] if span else None,
        "duration_ns": int(span["duration_ns"]) if span else None,
        "candidate_span_id": pool["span_id"] if pool else None,
        "candidate_duration_ns": int(pool["duration_ns"]) if pool else None,
    }


def replay_frame(rows: Iterable[Result]) -> pl.DataFrame:
    """One row per replayed query. Missing measurements are null, empty returns are zero.

    Use with iter_replay or report["queries"]. Sum overlap and denominator
    columns separately before dividing to compute recall across a group.
    """
    metrics = (
        "as_of_hits",
        "observed_hits",
        "observed_overlap",
        "observed_invalid",
        "observed_unknown",
        "pending_hits",
        "missed_hits",
        "dropped_hits",
        "candidate_hits",
        "candidate_invalid",
        "searchable_hits",
        "searchable_overlap",
        "searchable_candidate_overlap",
    )
    schema = {
        "query_id": pl.String,
        "snapshot": pl.String,
        "cutoff": pl.Int64,
        **_SPAN_SCHEMA,
        "observed_future": pl.Int64,
        **dict.fromkeys(metrics, pl.Int64),
    }

    def records() -> Iterator[dict[str, str | int | None]]:
        for row in rows:
            counts = summarize_results([row])
            observed = row.get("observed")
            yield {
                "query_id": row["id"],
                "snapshot": row["snapshot"],
                "cutoff": int(row["cutoff"]),
                **_span_fields(row.get("span"), row.get("candidate_span")),
                "observed_future": (
                    sum(hit["status"] == "future" for hit in observed)
                    if observed is not None
                    else None
                ),
                **{name: counts.get(name) for name in metrics},
            }

    return pl.DataFrame(records(), schema=schema)


def comparison_frame(rows: Iterable[Change]) -> pl.DataFrame:
    """One row per paired query for cohort, quality and span timing analysis.

    Durations are integer nanoseconds. A null rank means no valid target was
    returned. Check eligible_targets to distinguish a miss from an unlabeled query.
    """
    schema = {
        "query_id": pl.String,
        "snapshot": pl.String,
        "cutoff": pl.Int64,
        "eligible_targets": pl.Int64,
    }
    for name in ("baseline", "challenger"):
        schema.update({f"{name}_{field}": dtype for field, dtype in _SPAN_SCHEMA.items()})
        schema[f"{name}_target_rank"] = pl.Int64
        schema[f"{name}_invalid"] = pl.Int64
    metrics = ("targets", "before", "after", "lost", "gained")
    for name in ("published", "searchable"):
        schema.update({f"{name}_{field}": pl.Int64 for field in metrics})

    def records() -> Iterator[dict[str, str | int | None]]:
        for row in rows:
            record: dict[str, str | int | None] = {
                "query_id": row["id"],
                "snapshot": row["snapshot"],
                "cutoff": int(row["cutoff"]),
                "eligible_targets": len(row["eligible"]),
            }
            for name, side in (
                ("baseline", row["baseline"]),
                ("challenger", row["challenger"]),
            ):
                fields = _span_fields(side.get("span"), side.get("candidate_span"))
                record.update({f"{name}_{key}": value for key, value in fields.items()})
                record[f"{name}_target_rank"] = side["target_rank"]
                record[f"{name}_invalid"] = sum(
                    h["status"] != "visible" for h in side["observed"]
                )
            for name, delta in (
                ("published", row.get("published")),
                ("searchable", row.get("searchable")),
            ):
                if delta is not None:
                    record[f"{name}_targets"] = delta["targets"]
                    record[f"{name}_before"] = delta["before"]
                    record[f"{name}_after"] = delta["after"]
                    record[f"{name}_lost"] = len(delta["lost"])
                    record[f"{name}_gained"] = len(delta["gained"])
            yield record

    return pl.DataFrame(records(), schema=schema)


def _require(frame: pl.DataFrame, names: Iterable[str]) -> None:
    missing = set(names).difference(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")


def _column(
    frame: pl.DataFrame,
    name: str,
    allowed: tuple[pl.DataType | type[pl.DataType], ...],
    *,
    nullable: bool = False,
) -> pl.Series:
    s = frame[name]
    if s.dtype not in allowed:
        raise TypeError(f"{name} must have one of {allowed}, got {s.dtype}")
    if not nullable and s.null_count():
        raise ValueError(f"{name} cannot contain nulls")
    return s


def _claim_ids(claims: pl.DataFrame) -> tuple[pl.Series, pl.Series]:
    _require(claims, ("used_event_id", "used_revision"))
    ids = _column(claims, "used_event_id", (pl.String,), nullable=True)
    rev = _column(claims, "used_revision", (pl.Int64, pl.UInt64), nullable=True)
    if (ids.is_null() != rev.is_null()).any():
        raise ValueError("used_event_id and used_revision must be null together")
    if (ids == "").any() or (rev < 0).any():
        raise ValueError("expected a nonempty used_event_id and a nonnegative used_revision")
    return ids, rev


def _ids(frame: pl.DataFrame, key: str) -> list[str]:
    series = _column(frame, key, (pl.String,))
    if (series == "").any():
        raise ValueError(f"{key} cannot be empty")
    return series.to_list()


class FrameIndex:
    """Build once and join multiple unsorted batches against a fixed source.

    Source schema: entity, event_id, revision, event_time, available_at, value,
    deleted. Only these seven columns are indexed. Use the returned source
    positions to gather other payloads. The first identical copy wins.
    """

    def __init__(
        self,
        revisions: pl.DataFrame,
        *,
        unit: Unit,
        single_clock: bool = False,
    ) -> None:
        _check_unit(unit)
        _require(revisions, _REQUIRED)
        self._dtype = revisions.schema["event_time"]
        if self._dtype != pl.Int64 and not (
            isinstance(self._dtype, pl.Datetime)
            and self._dtype.time_zone == "UTC"
            and self._dtype.time_unit == unit
        ):
            raise TypeError(
                "event_time must be Int64 ticks or UTC Datetime in the given unit"
            )
        self._single = single_clock
        revisions_col = _column(revisions, "revision", (pl.Int64, pl.UInt64))
        if (revisions_col < 0).any():
            raise ValueError("revision cannot be negative")
        columns = (
            _ids(revisions, "entity"),
            _ids(revisions, "event_id"),
            revisions_col.to_list(),
            self._ticks(revisions, "event_time"),
            self._ticks(revisions, "available_at", nullable=True),
            _column(revisions, "value", (pl.Int64,), nullable=True).to_list(),
            _column(revisions, "deleted", (pl.Boolean,)).to_list(),
        )
        self._native = Native(single_clock, columns)
        # A DataFrame clone can still alias mutable Arrow or NumPy buffers.
        # Freeze the exact column values the index saw, including sub-µs ticks.
        self._source = pl.DataFrame(
            columns, schema=revisions.select(_REQUIRED).schema, orient="col"
        )

    def _ticks(self, frame: pl.DataFrame, key: str, *, nullable: bool = False) -> list[int]:
        # Cast before crossing Python: datetime objects would drop nanoseconds.
        return _column(frame, key, (self._dtype,), nullable=nullable).cast(pl.Int64).to_list()

    @property
    def stats(self) -> dict[str, int]:
        return self._native.stats()

    def positions(self, probes: pl.DataFrame) -> pl.Series:
        """Return one nullable source index per probe, preserving input order."""
        _require(probes, ("entity", "event_cutoff"))
        known = None
        if "known_at" in probes.columns:
            if self._single:
                raise ValueError("single_clock=True cannot accept a known_at column")
            known = self._ticks(probes, "known_at")
        positions = self._native.lookup_many(
            _ids(probes, "entity"), self._ticks(probes, "event_cutoff"), known
        )
        return pl.Series("source_row", positions, dtype=pl.get_index_type())

    def join(self, probes: pl.DataFrame) -> pl.DataFrame:
        """Left join source_row and match_* columns; reject name collisions."""
        output = ["source_row", *("match_" + key for key in _REQUIRED[1:])]
        conflicts = set(output).intersection(probes.columns)
        if conflicts:
            raise ValueError(f"output columns already exist: {sorted(conflicts)}")
        positions = self.positions(probes)
        return probes.hstack(
            [
                positions,
                *(
                    self._source[key].gather(positions).alias("match_" + key)
                    for key in _REQUIRED[1:]
                ),
            ]
        )

    def unknown_rows(self) -> pl.DataFrame:
        """Distinct unknown-availability revisions with their original row IDs."""
        return (
            self._source.with_row_index("source_row")
            .filter(pl.col("available_at").is_null())
            .unique(subset=list(_KEYS), keep="first", maintain_order=True)
        )

    def change_points(self) -> pl.DataFrame:
        """Materialize a shared-clock timeline for grouped backward join_asof."""
        if not self._single:
            raise ValueError("change_points requires single_clock=True")
        changes = [
            (entity, tick, position)
            for entity in self._source["entity"].unique()
            for tick, position in self._native.changes(entity)
        ]
        return (
            pl.DataFrame(
                changes,
                schema={
                    "entity": pl.String,
                    "event_cutoff": pl.Int64,
                    "source_row": pl.get_index_type(),
                },
                orient="row",
            )
            .with_columns(pl.col("event_cutoff").cast(self._dtype))
            .sort("event_cutoff", "entity")
        )
