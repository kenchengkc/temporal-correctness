"""Differential tests over valid histories. Increase REVISION_CASES for a longer run."""

import os
from dataclasses import replace
from itertools import product
from pathlib import Path

import duckdb
from hypothesis import given, settings
from hypothesis import strategies as st
from revision_index import History, Timeline

from temporal_correctness import Revision, Timestamp, historical_join

SQL = (Path(__file__).resolve().parents[2] / "checks" / "oracle.sql").read_text(
    encoding="utf-8"
)
Probe = tuple[str, int, int]


def sql_positions(rows: list[Revision], probes: list[Probe]) -> list[int | None]:
    with duckdb.connect(config={"threads": 1}) as db:
        db.execute(
            """
            CREATE TEMP TABLE revisions AS SELECT
                unnest(?::BIGINT[]) AS source_row, unnest(?::VARCHAR[]) AS entity,
                unnest(?::VARCHAR[]) AS event_id, unnest(?::UBIGINT[]) AS revision,
                unnest(?::BIGINT[]) AS event_time, unnest(?::BIGINT[]) AS available_at,
                unnest(?::BOOLEAN[]) AS deleted
            """,
            [
                list(range(len(rows))),
                [r.entity for r in rows],
                [r.event_id for r in rows],
                [r.revision for r in rows],
                [r.event_time.ticks for r in rows],
                [r.available_at.ticks if r.available_at else None for r in rows],
                [r.deleted for r in rows],
            ],
        )
        db.execute(
            """
            CREATE TEMP TABLE probes AS SELECT
                unnest(?::BIGINT[]) AS query_id, unnest(?::VARCHAR[]) AS entity,
                unnest(?::BIGINT[]) AS event_cutoff, unnest(?::BIGINT[]) AS known_at
            """,
            [list(range(len(probes))), *zip(*probes, strict=True)],
        )
        return [pos for (pos,) in db.execute(SQL).fetchall()]


def check_indexes(rows: list[Revision], probes: list[Probe]) -> list[int | None]:
    history = History(iter(rows), unit="s")
    timeline = Timeline(iter(rows), unit="s")
    entities = [e for e, _, _ in probes]
    cutoffs = [t for _, t, _ in probes]
    clocks = [k for _, _, k in probes]
    expected = sql_positions(rows, probes)
    assert history.lookup_many(entities, cutoffs, clocks) == expected
    assert [history.lookup(*q) for q in probes] == expected

    # On the diagonal the repository's original scan is a second oracle.
    first: dict[tuple[str, str, int], int] = {}
    for i, r in enumerate(rows):
        first.setdefault((r.entity, r.event_id, r.revision), i)

    def scan(entity: str, t: int) -> int | None:
        match = historical_join(rows, entity, Timestamp(t, "s")).match
        return first[entity, match.event_id, match.revision] if match else None

    diagonal = [(e, t) for e, t, k in probes if t == k]
    wanted = [scan(e, t) for e, t in diagonal]
    keys = [e for e, _ in diagonal]
    times = [t for _, t in diagonal]
    for index in (history, timeline):
        assert index.lookup_many(keys, times) == wanted
        assert [index.lookup(*q) for q in diagonal] == wanted

    for entity in sorted(set(entities)):
        unknown = historical_join(rows, entity, Timestamp(0, "s")).unknown_availability
        audit = sorted(first[entity, event_id, rev] for event_id, rev in unknown)
        assert history.unknown(entity) == timeline.unknown(entity) == audit

        # A winner can only change at one of the input timestamps. Check
        # every boundary, including changes that clear the last match.
        ticks = {
            stamp.ticks
            for r in rows
            if r.entity == entity
            for stamp in (r.event_time, r.available_at)
            if stamp is not None
        }
        changes: list[tuple[int, int | None]] = []
        previous = None
        for tick in sorted(ticks):
            position = scan(entity, tick)
            if position != previous:
                changes.append((tick, position))
                previous = position
        assert timeline.changes(entity) == changes
    return expected


@st.composite
def histories(draw: st.DrawFn) -> list[Revision]:
    # A small domain forces ties. One event time per key, arbitrary arrival
    # order per revision, with overlapping event IDs and repeated payloads.
    keys = st.tuples(st.sampled_from(["A", "B"]), st.sampled_from(["1", "10", "é", "🔔"]))
    rows = []
    for entity, event in draw(st.lists(keys, unique=True, max_size=8)):
        time = Timestamp(draw(st.integers(-2, 2)), "s")
        for rev in draw(st.lists(st.integers(0, 12), unique=True, min_size=1, max_size=4)):
            arrival = draw(st.sampled_from([-2, -1, 0, 1, 2, None]))
            rows.append(
                Revision(
                    entity,
                    event,
                    rev,
                    time,
                    Timestamp(arrival, "s") if arrival is not None else None,
                    draw(st.sampled_from([None, 0, 1])),
                    deleted=draw(st.booleans()),
                )
            )
    return draw(st.permutations(rows + rows[::3]))


@settings(max_examples=int(os.getenv("REVISION_CASES", "75")), deadline=None)
@given(histories())
def test_every_cutoff_pair(rows: list[Revision]) -> None:
    # Probe each boundary and its predecessor in nonmonotone order.
    ticks = (1, -2, 2, 0, -1, -3)
    probes = list(product(("B", "A"), ticks, ticks))
    probes.extend([("absent", 0, 0), *probes[:3]])
    expected = check_indexes(rows, probes)

    # Reverse, duplicate, and shift the two axes independently. Physical row
    # positions change, but the same logical records must still win.
    shifted = [
        replace(
            r,
            event_time=Timestamp(r.event_time.ticks + 23, "s"),
            available_at=(
                Timestamp(r.available_at.ticks - 11, "s") if r.available_at else None
            ),
        )
        for r in reversed(rows)
    ]
    changed = History(shifted + shifted, unit="s")
    actual = changed.lookup_many(
        [e for e, _, _ in probes],
        [t + 23 for _, t, _ in probes],
        [k - 11 for _, _, k in probes],
    )
    # Last copy in the original order is the first copy after reversal.
    last = {r: i for i, r in enumerate(rows)}
    assert actual == [
        len(rows) - 1 - last[rows[i]] if i is not None else None for i in expected
    ]


def test_equal_ticks_are_atomic() -> None:
    zero, one = Timestamp(0, "s"), Timestamp(1, "s")
    first = Revision("A", "10", 7, zero, zero, None)
    second = Revision("A", "2", 0, zero, zero, None)
    unknown = replace(second, revision=3, available_at=None)
    rows = [
        unknown,
        second,
        replace(second, revision=2, available_at=one, deleted=True),
        first,
        replace(second, revision=1, available_at=one),
        second,
        replace(first, revision=8, available_at=None),
        unknown,
    ]
    # "2" outranks "10" lexically until its higher, simultaneous deletion.
    probes = [("A", t, t) for t in (-1, 0, 1)]
    assert check_indexes(rows, probes) == [None, 1, 3]


def test_deletion_wave_and_late_stale_revisions() -> None:
    rows = []
    for i in range(129):
        row = Revision("A", str(i), 0, Timestamp(i - 64, "s"), Timestamp(0, "s"), i)
        rows += [
            row,
            replace(row, revision=2, available_at=Timestamp(1 + i % 2, "s"), deleted=True),
            replace(row, revision=1, available_at=Timestamp(4, "s")),
        ]
        if i % 17 == 0:
            rows.append(replace(row, revision=3, available_at=Timestamp(3, "s")))
    ticks = (-65, -64, -1, 0, 1, 2, 3, 4, 63, 64)
    check_indexes(rows[::-1], list(product(("A",), ticks, range(-1, 5))))


def test_integer_boundaries() -> None:
    low, high = -(1 << 63), (1 << 63) - 1
    last = (1 << 64) - 1
    first = Revision("A", "α", 0, Timestamp(low, "s"), Timestamp(low, "s"), low)
    rows = [
        first,
        replace(first, revision=last, available_at=Timestamp(high, "s"), deleted=True),
        replace(first, revision=last - 1, available_at=Timestamp(0, "s"), value=high),
        replace(first, event_id="β", event_time=Timestamp(high, "s")),
    ]
    ticks = (high, high - 1, low, low + 1, 0)
    check_indexes(rows, list(product(("A",), ticks, ticks)))
