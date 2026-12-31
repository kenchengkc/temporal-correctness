"""Boundary tests for Python validation, schema fidelity and Polars replay."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from revision_index import History, Revision, Timeline, Timestamp
from revision_index.polars import FrameIndex, aggregate_windows

BASE = Revision("A", "e", 1, Timestamp(1, "ns"), Timestamp(2, "ns"), 5)


@pytest.mark.parametrize("cls", [Timeline, History])
def test_python_boundary(cls: type[Timeline] | type[History]) -> None:
    with pytest.raises(ValueError, match="unit"):
        cls([BASE], unit="s")
    with pytest.raises(ValueError, match="unit"):
        cls([], unit="minutes")  # type: ignore[arg-type]
    for conflict in [
        replace(BASE, value=None),
        replace(BASE, deleted=True),
        replace(BASE, available_at=None),
    ]:
        with pytest.raises(ValueError, match="conflicting"):
            cls([BASE, conflict], unit="ns")
    with pytest.raises(ValueError, match="event time"):
        cls([BASE, replace(BASE, revision=2, event_time=Timestamp(5, "ns"))], unit="ns")
    for overflow in [
        replace(BASE, revision=2**64),
        replace(BASE, available_at=Timestamp(-(2**63) - 1, "ns")),
        replace(BASE, value=2**63),
    ]:
        with pytest.raises(OverflowError):
            cls([overflow], unit="ns")

    idx = cls([BASE], unit="ns")
    assert idx.unit == "ns" and idx.stats["events"] == 1
    assert idx.lookup_many([], []) == []
    with pytest.raises(ValueError, match="lengths"):
        idx.lookup_many(["A"], [])
    with pytest.raises(ValueError, match="empty"):
        idx.lookup("", 1)
    with pytest.raises(TypeError):
        idx.lookup_many(["A"], [True])
    with pytest.raises(TypeError):
        idx.lookup_many("A", [1])
    with pytest.raises(OverflowError):
        idx.lookup("A", 2**63)


def test_independent_clock_arity_and_concurrent_batch_readers() -> None:
    history = History([BASE], unit="ns")
    with pytest.raises(ValueError, match="lengths"):
        history.lookup_many(["A"], [1], [])
    with pytest.raises(TypeError):
        history.lookup("A", 1, False)

    def query(when: int) -> list[int | None]:
        return history.lookup_many(["A"] * 4096, [1] * 4096, [when] * 4096)

    with ThreadPoolExecutor(4) as pool:
        for when, answer in enumerate(pool.map(query, range(8))):
            assert answer == [None if when < 2 else 0] * 4096


def frames() -> tuple[pl.DataFrame, pl.DataFrame]:
    revisions = pl.DataFrame(
        {
            "entity": ["A", "A", "A", "A", "A", "B", "B"],
            "event_id": ["e", "e", "f", "f", "e", "q", "q"],
            "revision": [0, 2, 0, 1, 3, 7, 7],
            "event_time": [1, 1, 2, 2, 1, 2, 2],
            "available_at": [2, 4, 3, 5, 6, None, None],
            "value": [None, 55, 77, None, None, 11, 11],
            "deleted": [False, False, False, True, True, False, False],
        }
    )
    probes = pl.DataFrame(
        {"entity": ["A", "B", "A", "A", "A", "Z", "A"], "event_cutoff": [6, 5, 3, 2, 4, 8, 5]}
    )
    return revisions, probes


@pytest.mark.parametrize("datetime", [True, False])
def test_replay_as_native_polars_asof(datetime: bool) -> None:
    rows, probes = frames()
    if datetime:
        ns = pl.Datetime("ns", "UTC")
        rows = rows.with_columns(pl.col("event_time", "available_at").cast(ns))
        probes = probes.with_columns(pl.col("event_cutoff").cast(ns))
    index = FrameIndex(rows, unit="ns", single_clock=True)
    changes = index.change_points()
    assert changes["source_row"].to_list() == [0, 2, 1, None]
    assert index.unknown_rows()["source_row"].to_list() == [5]
    joined = index.join(probes)
    assert joined["source_row"].to_list() == [None, None, 2, 0, 2, None, 1]
    assert joined["match_value"].to_list() == [None, None, 77, None, 77, None, 55]
    assert joined["match_event_time"].dtype == rows["event_time"].dtype
    assert joined.select(probes.columns).equals(probes)
    # Compare independent Polars replay. A missing transition-to-null would
    # carry the deleted record forward forever.
    replay = (
        probes.with_row_index()
        .sort("event_cutoff")
        .join_asof(changes, on="event_cutoff", by="entity", check_sortedness=False)
        .sort("index")
    )
    assert replay["source_row"].equals(joined["source_row"])
    assert index.join(probes.clear()).height == 0
    assert FrameIndex(rows.clear(), unit="ns").join(probes)["source_row"].null_count() == 7
    assert FrameIndex(rows.clear(), unit="ns", single_clock=True).change_points().is_empty()


def test_frame_two_clocks_unsorted_and_snapshot_isolation() -> None:
    rows, probes = frames()
    index = FrameIndex(rows, unit="ns")
    rows.replace_column(5, pl.Series("value", [-1] * rows.height))
    probes = probes.with_columns(pl.lit(4, dtype=pl.Int64).alias("known_at"))
    probes = probes.with_columns(pl.lit(1, dtype=pl.Int64).alias("event_cutoff"))
    assert index.positions(probes).to_list() == [1, None, 1, 1, 1, None, 1]
    assert index.join(probes)["match_value"][0] == 55
    with pytest.raises(ValueError, match="single_clock"):
        index.change_points()
    with pytest.raises(ValueError, match="known_at"):
        FrameIndex(rows, unit="ns", single_clock=True).join(probes)


def test_refuse_ambiguous_frames() -> None:
    rows, probes = frames()
    for expr in [
        pl.col("entity").cast(pl.Enum(["B", "A"])),
        pl.col("available_at").cast(pl.Datetime("ns", "UTC")),
        pl.col("event_time").cast(pl.Datetime("ns")),
        pl.col("deleted").cast(pl.Int64),
        pl.col("revision").cast(pl.Float64),
    ]:
        with pytest.raises(TypeError):
            FrameIndex(rows.with_columns(expr), unit="ns")
    with pytest.raises(ValueError, match="missing"):
        FrameIndex(rows.drop("deleted"), unit="ns")
    with pytest.raises(ValueError, match="negative"):
        FrameIndex(rows.with_columns(pl.lit(-1, dtype=pl.Int64).alias("revision")), unit="ns")
    index = FrameIndex(rows, unit="ns")
    with pytest.raises(ValueError, match="already exist"):
        index.join(probes.with_columns(pl.lit(1).alias("match_value")))
    with pytest.raises(ValueError, match="null"):
        index.join(probes.with_columns(pl.lit(None, dtype=pl.Int64).alias("known_at")))
    with pytest.raises(TypeError):
        index.join(probes.with_columns(pl.col("event_cutoff").cast(pl.Datetime("ns", "UTC"))))


def test_source_buffers_cannot_rewrite_the_past() -> None:
    events = np.array([1, 2, 3], dtype=np.int64)
    available = events.copy()
    values = events * 10
    source = pl.DataFrame(
        {
            "entity": ["A"] * 3,
            "event_id": ["e", "f", "g"],
            "revision": [0, 0, 0],
            "event_time": events,
            "available_at": available,
            "value": values,
            "deleted": [False] * 3,
        }
    )
    index = FrameIndex(source, unit="ns")
    events[1], available[1], values[1] = 900, 901, 9999
    joined = index.join(pl.DataFrame({"entity": ["A"], "event_cutoff": [2]}))
    assert joined.select("match_event_time", "match_available_at", "match_value").row(0) == (
        2,
        2,
        20,
    )


def test_nearest_validates_ticks_and_identity() -> None:
    h = History([BASE, BASE], unit="ns")
    assert h.nearest("A", 0, event_cutoff=1, known_at=2) == 0
    assert h.nearest("A", 0, event_cutoff=1, known_at=1) is None
    with pytest.raises(ValueError, match="empty"):
        h.nearest("", 0, event_cutoff=1, known_at=2)
    with pytest.raises(TypeError, match="integer"):
        h.nearest("A", True, event_cutoff=1, known_at=2)
    with pytest.raises(OverflowError):
        h.nearest("A", -(2**63) - 1, event_cutoff=1, known_at=2)


@pytest.mark.parametrize("datetime", [False, True])
def test_exact_sums_and_nulls(datetime: bool) -> None:
    rows, _ = frames()
    rows = rows.with_columns(
        pl.Series("value", [None, 2**63 - 1, 2**63 - 1, None, -(2**63), 11, 11])
    )
    probes = pl.DataFrame(
        {
            "entity": ["A", "A", "A", "B", "A"],
            "event_start": [1, 1, 1, 1, 2],
            "event_cutoff": [2, 1, 2, 2, 2],
            "known_at": [4, 2, 6, 6, 3],
            "customer_id": ["b", "a", "c", "f", "e"],
        }
    )
    if datetime:
        ns = pl.Datetime("ns", "UTC")
        rows = rows.with_columns(pl.col("event_time", "available_at").cast(ns))
        probes = probes.with_columns(
            pl.col("event_start", "event_cutoff", "known_at").cast(ns)
        )
    result_cols = ["window_count", "window_valid", "window_sum"]
    out = aggregate_windows(rows, probes, unit="ns")
    assert out.select(probes.columns).equals(probes)
    assert out.select(result_cols).dtypes == [pl.UInt32, pl.UInt32, pl.Int128]
    assert out.select(result_cols).rows() == [
        (2, 2, 2**64 - 2),
        (1, 0, None),
        (0, 0, None),
        (0, 0, None),
        (1, 1, 2**63 - 1),
    ]
    empty = aggregate_windows(rows, probes.clear(), unit="ns")
    assert empty.is_empty() and empty.schema == out.schema
    missing = aggregate_windows(rows.clear(), probes, unit="ns")
    assert missing.select(result_cols).rows() == [(0, 0, None)] * probes.height


def test_invalid_queries_and_unseen_conflicts() -> None:
    rows, probes = frames()
    probes = probes.with_columns(
        event_start=pl.lit(0, dtype=pl.Int64), known_at=pl.col("event_cutoff")
    )
    with pytest.raises(ValueError, match="missing"):
        aggregate_windows(rows, probes.drop("known_at"), unit="ns")
    with pytest.raises(ValueError, match="query 0"):
        aggregate_windows(
            rows, probes.with_columns(event_start=pl.lit(7, dtype=pl.Int64)), unit="ns"
        )
    with pytest.raises(ValueError, match="null"):
        aggregate_windows(
            rows, probes.with_columns(known_at=pl.lit(None, dtype=pl.Int64)), unit="ns"
        )
    with pytest.raises(TypeError, match="event_start"):
        aggregate_windows(
            rows,
            probes.with_columns(
                event_start=pl.col("event_start").cast(pl.Datetime("ns", "UTC"))
            ),
            unit="ns",
        )
    with pytest.raises(ValueError, match="already exist"):
        aggregate_windows(rows, probes.with_columns(window_valid=pl.lit(1)), unit="ns")
    duplicate = rows.tail(1).with_columns(deleted=pl.lit(True))
    with pytest.raises(ValueError, match="conflicting"):
        aggregate_windows(rows.vstack(duplicate), probes.clear(), unit="ns")


@pytest.mark.parametrize("partitions", [1, 2, 17])
def test_partitioned_windows_cover_every_entity_and_preserve_errors(partitions: int) -> None:
    rows, probes = frames()
    rows = rows.with_columns(pl.col("entity").replace("B", "unqueried"))
    probes = probes.with_columns(
        event_start=pl.lit(0, dtype=pl.Int64),
        known_at=pl.col("event_cutoff"),
        index=pl.lit("untouched"),
        bucket=pl.lit(True),
    )
    for source in (rows, rows.clear()):
        for queries in (probes, probes.clear()):
            result = aggregate_windows(source, queries, unit="ns", partitions=partitions)
            assert result.equals(aggregate_windows(source, queries, unit="ns"))

    # A bad source-only group must fail even with no matching queries.
    conflict = rows.with_columns(deleted=pl.col("deleted") | (pl.int_range(pl.len()) == 6))
    with pytest.raises(ValueError, match="rows 5 and 6"):
        aggregate_windows(conflict, probes, unit="ns", partitions=partitions)
    with pytest.raises(ValueError, match="query 5"):
        aggregate_windows(
            rows,
            probes.with_columns(
                event_start=pl.when(pl.col("entity") == "Z")
                .then(9)
                .otherwise(0)
                .cast(pl.Int64)
            ),
            unit="ns",
            partitions=partitions,
        )


@pytest.mark.parametrize("n", [False, 0, -2, 2**32])
def test_bad_partition_count(n: int) -> None:
    rows, probes = frames()
    with pytest.raises(ValueError, match="partitions"):
        aggregate_windows(rows, probes, unit="ns", partitions=n)


@pytest.mark.parametrize("datetime", [True, False])
def test_nearest_join_ties_limits_and_withdrawals(datetime: bool) -> None:
    rows, _ = frames()
    rows = rows.with_columns(pl.col("event_time") * 2)
    probes = pl.DataFrame(
        {
            "entity": ["A", "A", "A", "A", "A", "Z"],
            "target": [3, 3, 3, 6, 3, 3],
            "event_cutoff": [4, 3, 4, 4, 4, 4],
            "known_at": [4, 4, 5, 3, 6, 3],
        }
    )
    if datetime:
        ns = pl.Datetime("ns", "UTC")
        rows = rows.with_columns(pl.col("event_time", "available_at").cast(ns))
        probes = probes.with_columns(pl.col("target", "event_cutoff", "known_at").cast(ns))
    index = FrameIndex(rows, unit="ns")
    assert index.join_nearest(probes)["source_row"].to_list() == [2, 1, 1, 2, None, None]
    result = index.join_nearest(probes, tolerance=1)
    assert result.select(probes.columns).equals(probes)
    assert result["source_row"].to_list() == [2, 1, 1, None, None, None]
    assert result["match_value"].to_list() == [77, 55, 55, None, None, None]
    assert result["match_event_time"].dtype == rows["event_time"].dtype
    assert result.select(pl.exclude(probes.columns)).tail(3).null_count().row(0) == (3,) * 7
    assert index.join_nearest(probes.clear(), tolerance=0).equals(result.clear())
    empty = FrameIndex(rows.clear(), unit="ns")
    assert empty.join_nearest(probes, tolerance=0)["source_row"].null_count() == len(probes)


def test_nearest_join_tolerance_and_schema() -> None:
    rows, _ = frames()
    low, high = -(2**63), 2**63 - 1
    source = rows.head(1).with_columns(event_time=pl.lit(low, dtype=pl.Int64))
    probes = pl.DataFrame(
        {"entity": ["A"], "target": [high], "event_cutoff": [0], "known_at": [2]}
    )
    index = FrameIndex(source, unit="ns")
    assert index.join_nearest(probes, tolerance=2**64 - 1)["source_row"][0] == 0
    assert index.join_nearest(probes, tolerance=2**64 - 2)["source_row"][0] is None
    for limit in (-1, True, 2**64):
        with pytest.raises(ValueError, match="tolerance"):
            index.join_nearest(probes, tolerance=limit)
    with pytest.raises(ValueError, match="two clocks"):
        FrameIndex(source, unit="ns", single_clock=True).join_nearest(probes)
    with pytest.raises(ValueError, match="known_at"):
        index.join_nearest(probes.drop("known_at"))
    with pytest.raises(ValueError, match="match_value"):
        index.join_nearest(probes.with_columns(match_value=pl.lit(None)))
    with pytest.raises(TypeError, match="target"):
        index.join_nearest(probes.with_columns(pl.col("target").cast(pl.Float64)))
