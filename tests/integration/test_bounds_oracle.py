"""Compare interval audits with a per-claim DuckDB query over valid histories."""

import random
from itertools import product
from pathlib import Path

import duckdb
import polars as pl
from revision_index.bounds import audit_bounds

SQL = Path(__file__).resolve().parents[2] / "checks" / "bounds_oracle.sql"
OUTPUT = ["audit_status", "possible_rows", "no_match_possible"]

Row = tuple[str, str, int, int, int, int, int | None, bool]
Probe = tuple[int, str, int, int, str | None, int | None]


def check(rows: list[Row], probes: list[Probe]) -> list[tuple[str, int, bool]]:
    source = pl.DataFrame(
        rows,
        orient="row",
        schema={
            "entity": pl.String,
            "event_id": pl.String,
            "revision": pl.UInt64,
            "event_time": pl.Int64,
            "earliest": pl.Int64,
            "latest": pl.Int64,
            "value": pl.Int64,
            "deleted": pl.Boolean,
        },
    )
    claims = pl.DataFrame(
        probes,
        orient="row",
        schema={
            "query_id": pl.Int64,
            "entity": pl.String,
            "event_cutoff": pl.Int64,
            "known_at": pl.Int64,
            "used_event_id": pl.String,
            "used_revision": pl.UInt64,
        },
    )
    actual = audit_bounds(source, claims, unit="s").sort("query_id").select(OUTPUT)
    with duckdb.connect(config={"threads": 1}) as db:
        db.register("revisions", source.to_arrow())
        db.register("claims", claims.to_arrow())
        result = db.execute(SQL.read_text(encoding="utf-8"))
        description = result.description
        assert description is not None
        assert [column[0] for column in description] == OUTPUT
        expected = result.fetchall()
    assert actual.rows() == expected
    return expected


def test_tied_events_and_uncertain_deletion() -> None:
    last = 2**64 - 1
    rows: list[Row] = [
        ("X", "a", 0, 1, 0, 2, 7, False),
        ("X", "b", 0, 1, 1, 1, 7, False),
        ("X", "b", 1, 1, 3, 3, 7, False),
        ("X", "b", last, 1, 1, 3, None, True),
    ]
    probes: list[Probe] = [
        (50, "X", 1, 3, "b", 1),
        (40, "X", 1, 3, "a", 0),
        (30, "X", 1, 2, None, None),
        (20, "X", 1, 1, None, None),
        (10, "X", 0, 3, None, None),
    ]
    assert check(rows + rows, probes) == [
        ("certain", 0, True),
        ("ambiguous", 2, True),
        ("impossible", 2, False),
        ("certain", 1, False),
        ("impossible", 1, False),
    ]
    assert check([], probes)[0] == ("certain", 0, True)
    assert check(rows, []) == []


def test_seeded_independent_release_windows() -> None:
    rng = random.Random(31829)
    rows: list[Row] = []
    probes: list[Probe] = []
    for i in range(16):
        entity = str(i)
        used: list[tuple[str | None, int | None]] = [(None, None), ("missing", 0)]
        for event in ("1", "10", "é", "e\u0301"):
            time = rng.randint(-1, 1)
            for rev in rng.sample([0, 1, 2**63, 2**64 - 1], rng.randint(1, 4)):
                start = rng.randint(-2, 2)
                end = rng.randint(start, 2)
                rows.append((entity, event, rev, time, start, end, 0, rng.random() < 0.3))
                used.append((event, rev))
        for cutoff, known, (key, revision) in product(range(-2, 2), range(-3, 3), used):
            probes.append((len(probes), entity, cutoff, known, key, revision))
    rows.extend(rows[::3])
    rng.shuffle(rows)
    rng.shuffle(probes)
    check(rows, probes)
