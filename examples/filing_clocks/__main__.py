"""Measure the effect of replacing recorded filing times with New York dates."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
from revision_index.bounds import audit_bounds

DIGEST = "cb31480e8d6b7185624fc0f8f6bb43b6263793bb550cb653ba0a8ffed0844a44"
PGR_SUBMISSIONS = Path(__file__).with_name("pgr.json")
EASTERN = ZoneInfo("America/New_York")
CLOCKS = (time(9, 30), time(16), time(16, 48))


def tick(day: date, clock: time = time.min) -> int:
    return int(datetime.combine(day, clock, EASTERN).timestamp())


def winner(history: list[tuple[int, str, int]], cutoff: int) -> str | None:
    # There is one document per period and no amendments in this snapshot.
    latest = max(
        (
            (event, doc)
            for event, doc, release in history
            if event <= cutoff and release <= cutoff
        ),
        default=None,
    )
    return latest[1] if latest else None


def frames(records: Iterable[dict[str, str]]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build source intervals and independently compute claims using the recorded clock."""
    histories: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
    days: set[tuple[str, date]] = set()
    rows = []
    for row in records:
        entity = f"{row['cik']}:{row['form_type']}"
        doc = row["document_id"]
        event = tick(date.fromisoformat(row["period_end_date"]))
        arrival = datetime.fromisoformat(row["available_at"])
        day = arrival.astimezone(EASTERN).date()
        recorded = int(arrival.timestamp())
        start = tick(day)
        end = tick(day + timedelta(days=1)) - 1
        if event > start:
            raise ValueError(f"period ends after arrival for {doc}")
        histories[entity].append((event, doc, recorded))
        days.add((entity, day))
        rows.append((entity, doc, event, start, end, recorded))

    claims = []
    for entity, day in sorted(days):
        history = histories[entity]
        # For an intraday probe, rounding every arrival to midnight includes
        # every filing from that day. Rounding to the last second excludes them.
        midnight = winner(history, tick(day + timedelta(days=1)) - 1)
        end_of_day = winner(history, tick(day) - 1)
        for clock in CLOCKS:
            at = tick(day, clock)
            claims.append((entity, day, clock, at, winner(history, at), midnight, end_of_day))

    source = pl.DataFrame(
        rows,
        schema=["entity", "event_id", "event_time", "earliest", "latest", "recorded"],
        orient="row",
    ).with_columns(
        revision=pl.lit(1, pl.Int64), value=pl.lit(None, pl.Int64), deleted=pl.lit(False)
    )
    probes = pl.DataFrame(
        claims,
        schema=[
            "entity",
            "day",
            "clock",
            "known_at",
            "used_event_id",
            "midnight",
            "end_of_day",
        ],
        orient="row",
        infer_schema_length=None,
    ).with_columns(
        event_cutoff=pl.col("known_at"),
        used_revision=pl.when(pl.col("used_event_id").is_not_null()).then(
            pl.lit(1, pl.Int64)
        ),
    )
    return source, probes


def compare_sources(records: list[dict[str, str]], submissions: Path) -> pl.DataFrame:
    """Compare the same documents under two clocks at 09:30 on each snapshot day."""
    feed = json.loads(submissions.read_text(encoding="utf-8"))
    recent = feed["filings"]["recent"]
    accepted = dict(zip(recent["accessionNumber"], recent["acceptanceDateTime"], strict=True))
    ticks = []
    for record in records:
        key = record["accession_number"]
        if record["cik"] != feed["cik"] or key not in accepted:
            raise ValueError(f"missing SEC acceptance time for {key}")
        timestamp = datetime.fromisoformat(accepted[key])
        if timestamp.tzinfo is None or timestamp.microsecond:
            raise ValueError(f"expected whole seconds with an offset for {key}")
        ticks.append(int(timestamp.timestamp()))

    source, _ = frames(records)
    source = source.with_columns(sec=pl.Series(ticks)).with_columns(
        earliest=pl.min_horizontal("recorded", "sec"),
        latest=pl.max_horizontal("recorded", "sec"),
    )
    probes = []
    for row in source.iter_rows(named=True):
        day = datetime.fromtimestamp(row["recorded"], EASTERN).date()
        at = tick(day, time(9, 30))
        group = source.filter(pl.col("entity") == row["entity"])
        recorded, sec = (
            winner(group.select("event_time", "event_id", clock).rows(), at)
            for clock in ("recorded", "sec")
        )
        probes.append(
            (row["entity"], row["event_id"], row["sec"] - row["recorded"], at, recorded, sec)
        )
    claims = pl.DataFrame(
        probes,
        schema=[
            "entity",
            "document_id",
            "difference_s",
            "event_cutoff",
            "at_open_snapshot",
            "at_open_sec",
        ],
        orient="row",
        schema_overrides={"at_open_snapshot": pl.String, "at_open_sec": pl.String},
    ).with_columns(
        used_event_id=pl.col("at_open_snapshot"),
        used_revision=pl.when(pl.col("at_open_snapshot").is_not_null()).then(
            pl.lit(1, pl.Int64)
        ),
    )
    return audit_bounds(source, claims, unit="s")


def replay(path: Path, submissions: Path = PGR_SUBMISSIONS) -> None:
    data = gzip.decompress(path.read_bytes())
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("input does not match the frozen FDRE snapshot")
    records = list(csv.DictReader(data.decode("utf-8").splitlines()))
    rows, claims = frames(records)

    recorded = rows.with_columns(earliest=pl.col("recorded"), latest=pl.col("recorded"))
    exact = audit_bounds(recorded, claims, unit="s")
    daily = audit_bounds(rows, claims, unit="s")
    if exact["audit_status"].to_list() != ["certain"] * len(claims):
        raise AssertionError("exact bounds did not recover the recorded winners")
    if daily["audit_status"].to_list() != ["ambiguous"] * len(claims):
        raise AssertionError(
            "whole-day bounds should leave every arrival-day claim ambiguous"
        )

    print(
        f"{len(rows):,} filings, {len(claims):,} claims certain with recorded times "
        "and ambiguous with dates"
    )
    print("Local time   Probes   Midnight misses   End-of-day misses")
    for clock, expected in zip(
        CLOCKS, [(5044, 656), (3268, 2432), (1454, 4247)], strict=True
    ):
        batch = daily.filter(pl.col("clock") == clock)
        counts = Counter(batch.select("possible_rows", "no_match_possible").iter_rows())
        if counts != {(1, True): 500, (2, False): 5199, (3, False): 1}:
            raise AssertionError((clock, counts))
        early = batch["midnight"].ne_missing(batch["used_event_id"])
        late = batch["end_of_day"].ne_missing(batch["used_event_id"])
        if (early.sum(), late.sum()) != expected:
            raise AssertionError((clock, early.sum(), late.sum()))
        print(f"{clock:%H:%M} {len(batch):>13,} {early.sum():>17,} {late.sum():>19,}")
        for row in batch.filter(early & late).iter_rows(named=True):
            print(
                f"Both missed {row['entity']} on {row['day']} at {clock:%H:%M} ET. "
                f"Recorded {row['used_event_id']}, midnight {row['midnight']}, "
                f"end of day {row['end_of_day']}, {row['possible_rows']} possible filings."
            )

    # The archived SEC excerpt covers the six recent PGR reports in the snapshot.
    pgr = [
        r
        for r in records
        if r["cik"] == "0000080661" and r["period_end_date"] >= "2022-12-31"
    ]
    checks = compare_sources(pgr, submissions)
    changed = checks.filter(pl.col("difference_s") != 0)
    print(f"PGR acceptance timestamps differ for {len(changed)} of {len(pgr)} reports.")
    for row in changed.iter_rows(named=True):
        print(
            f"Document {row['document_id']}, SEC minus snapshot {row['difference_s']:+d}s. "
            f"At 09:30 ET, snapshot {row['at_open_snapshot']}, SEC {row['at_open_sec'] or 'no match'}, "
            f"snapshot claim {row['audit_status']}."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="path to hu5_filings_20260907.csv.gz")
    parser.add_argument(
        "--submissions", type=Path, default=PGR_SUBMISSIONS, help="PGR SEC submissions JSON"
    )
    args = parser.parse_args()
    replay(args.snapshot, args.submissions)
