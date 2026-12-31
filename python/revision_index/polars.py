"""Eager Polars adapter. Importing revision_index itself requires no Polars."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

import polars as pl

from . import Unit, _check_unit
from ._native import Native, window_stats
from .compare import Change
from .replay import Result, SpanInfo, summarize_results

if TYPE_CHECKING:
    from ._native import Columns

_KEYS = ("entity", "event_id", "revision")
_DATA = ("event_time", "available_at", "value", "deleted")
_REQUIRED = _KEYS + _DATA
_MATCH = ("source_row", *("match_" + key for key in _REQUIRED[1:]))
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


def _ticks(
    frame: pl.DataFrame, dtype: pl.DataType, key: str, *, nullable: bool = False
) -> list[int]:
    # Cast before crossing Python: datetime objects would drop nanoseconds.
    return _column(frame, key, (dtype,), nullable=nullable).cast(pl.Int64).to_list()


def _source_columns(revisions: pl.DataFrame, unit: Unit) -> tuple[pl.DataType, Columns]:
    _check_unit(unit)
    _require(revisions, _REQUIRED)
    dtype = revisions.schema["event_time"]
    if dtype != pl.Int64 and not (
        isinstance(dtype, pl.Datetime)
        and dtype.time_zone == "UTC"
        and dtype.time_unit == unit
    ):
        raise TypeError("event_time must be Int64 ticks or UTC Datetime in the given unit")
    revisions_col = _column(revisions, "revision", (pl.Int64, pl.UInt64))
    if (revisions_col < 0).any():
        raise ValueError("revision cannot be negative")
    columns: Columns = (
        _ids(revisions, "entity"),
        _ids(revisions, "event_id"),
        revisions_col.to_list(),
        _ticks(revisions, dtype, "event_time"),
        _ticks(revisions, dtype, "available_at", nullable=True),
        _column(revisions, "value", (pl.Int64,), nullable=True).to_list(),
        _column(revisions, "deleted", (pl.Boolean,)).to_list(),
    )
    return dtype, columns


def _check_output(probes: pl.DataFrame, output: Iterable[str]) -> None:
    conflicts = set(output).intersection(probes.columns)
    if conflicts:
        raise ValueError(f"output columns already exist: {sorted(conflicts)}")


def _window_block(
    revisions: pl.DataFrame,
    probes: pl.DataFrame,
    unit: Unit,
    positions: tuple[list[int], list[int]] | None = None,
) -> pl.DataFrame:
    dtype, columns = _source_columns(revisions, unit)
    count, valid, total = window_stats(
        columns,
        _ids(probes, "entity"),
        _ticks(probes, dtype, "event_start"),
        _ticks(probes, dtype, "event_cutoff"),
        _ticks(probes, dtype, "known_at"),
        positions,
    )
    return pl.DataFrame(
        [
            pl.Series("window_count", count, dtype=pl.UInt32),
            pl.Series("window_valid", valid, dtype=pl.UInt32),
            pl.Series("window_sum", total, dtype=pl.Int128),
        ]
    )


def _partitions(frame: pl.DataFrame, n: int) -> dict[int, pl.Series]:
    # Hash only routes an entity. The engine still compares the complete keys.
    groups = (
        (_column(frame, "entity", (pl.String,)).hash() % n)
        .to_frame("bucket")
        .with_row_index()
        .group_by("bucket")
        .agg("index")
    )
    return dict(zip(groups["bucket"], groups["index"], strict=True))


def aggregate_windows(
    revisions: pl.DataFrame, probes: pl.DataFrame, *, unit: Unit, partitions: int = 1
) -> pl.DataFrame:
    """Append live count, non-null count and exact sum to each probe.

    Use the FrameIndex source schema. Each probe supplies entity, event_start,
    event_cutoff and known_at. All bounds are inclusive. An empty or all-null
    window has a null sum. A reversed interval raises ValueError.

    Set partitions above one to copy smaller groups across the Python boundary.
    All rows for one entity stay together, including unqueried revisions.
    Errors name original positions. Any invalid group can fail first.
    """
    if type(partitions) is not int or not 1 <= partitions <= 2**32 - 1:
        raise ValueError("partitions must be an integer between 1 and 2**32 - 1")
    fields = ("entity", "event_start", "event_cutoff", "known_at")
    _require(probes, fields)
    _require(revisions, _REQUIRED)
    _check_output(probes, ("window_count", "window_valid", "window_sum"))
    if partitions == 1 or (revisions.is_empty() and probes.is_empty()):
        return probes.hstack(_window_block(revisions, probes, unit))

    rows = revisions.select(_REQUIRED)
    windows = probes.select(fields)
    sources = _partitions(rows, partitions)
    queries = _partitions(windows, partitions)
    empty = pl.Series(dtype=pl.get_index_type())
    blocks = []
    for key in sources.keys() | queries.keys():
        r = sources.get(key, empty)
        q = queries.get(key, empty)
        block = _window_block(
            rows[r],
            windows[q],
            unit,
            (r.to_list(), q.to_list()),
        )
        blocks.append(block.with_columns(q.alias("position")))
    return probes.hstack(pl.concat(blocks).sort("position").drop("position"))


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
        self._single = single_clock
        self._dtype, columns = _source_columns(revisions, unit)
        self._native = Native(single_clock, columns)
        # A DataFrame clone can still alias mutable Arrow or NumPy buffers.
        # Freeze the exact column values the index saw, including sub-µs ticks.
        self._source = pl.DataFrame(
            columns, schema=revisions.select(_REQUIRED).schema, orient="col"
        )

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
            known = _ticks(probes, self._dtype, "known_at")
        positions = self._native.lookup_many(
            _ids(probes, "entity"), _ticks(probes, self._dtype, "event_cutoff"), known
        )
        return pl.Series("source_row", positions, dtype=pl.get_index_type())

    def join(self, probes: pl.DataFrame) -> pl.DataFrame:
        """Left join source_row and match_* columns; reject name collisions."""
        _check_output(probes, _MATCH)
        return self._gather(probes, self.positions(probes))

    def join_nearest(
        self, probes: pl.DataFrame, *, tolerance: int | None = None
    ) -> pl.DataFrame:
        """Left join the visible event closest to target under both hard cutoffs.

        Supply entity, target, event_cutoff and known_at. Ties prefer later
        times, then greater IDs. Tolerance is an inclusive distance in ticks.
        Matches outside it leave the source position and all payloads null.
        """
        if self._single:
            raise ValueError("join_nearest requires two clocks")
        if tolerance is not None and (
            type(tolerance) is not int or not 0 <= tolerance < 2**64
        ):
            raise ValueError("tolerance must be an unsigned 64-bit integer or None")
        _check_output(probes, _MATCH)
        _require(probes, ("entity", "target", "event_cutoff", "known_at"))
        result = self._native.nearest_many(
            _ids(probes, "entity"),
            _ticks(probes, self._dtype, "target"),
            _ticks(probes, self._dtype, "event_cutoff"),
            _ticks(probes, self._dtype, "known_at"),
        )
        positions = pl.Series("source_row", result, dtype=pl.get_index_type())
        if tolerance is not None:
            # Widen before subtraction. Two signed ticks can be 2**64 - 1 apart.
            matched = self._source["event_time"].gather(positions).cast(pl.Int64)
            target = probes["target"].cast(pl.Int64)
            gap = (matched.cast(pl.Int128) - target.cast(pl.Int128)).abs()
            positions = positions.set((gap > tolerance).fill_null(False), None)
        return self._gather(probes, positions)

    def _gather(self, probes: pl.DataFrame, positions: pl.Series) -> pl.DataFrame:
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
