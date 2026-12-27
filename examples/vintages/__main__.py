"""Replay six US real GDP releases with separate observation and release clocks."""

import argparse
import csv
from collections import Counter
from datetime import datetime
from itertools import permutations, product
from pathlib import Path

from revision_index import History, Timeline

from temporal_correctness import Match, Revision, Timestamp, historical_join

SERIES = "US_REAL_GDP_GROWTH"


def seconds(iso_utc: str) -> int:
    if not iso_utc.endswith("Z"):
        raise ValueError("expected a UTC timestamp ending in Z")
    return int(datetime.fromisoformat(iso_utc).timestamp())


DAILY = range(seconds("2025-04-01T16:00:00Z"), seconds("2025-10-01T16:00:00Z"), 86_400)


def releases() -> list[Revision]:
    with Path(__file__).with_name("gdp.csv").open(encoding="utf-8", newline="") as f:
        return [
            Revision(
                SERIES,
                record["quarter"],
                int(record["revision"]),
                Timestamp(seconds(record["event_time"]), "s"),
                Timestamp(seconds(record["published_at"]), "s"),
                int(record["change_bp"]),
            )
            for record in csv.DictReader(f)
        ]


def audit_days(rows: list[Revision], history: History) -> None:
    counts: Counter[str] = Counter()
    for cutoff in DAILY:
        pos = history.lookup(SERIES, cutoff)
        visible = rows[pos] if pos is not None else None
        actual = Match(visible.event_id, visible.revision, visible.value) if visible else None
        expected = historical_join(rows, SERIES, Timestamp(cutoff, "s")).match
        if actual != expected:
            raise AssertionError((cutoff, actual, expected))

        # Deliberate leak: take the newest completed quarter's last revision
        # in this file, ignoring whether that publication has happened yet.
        hindsight = max(
            (row for row in rows if row.event_time.ticks <= cutoff),
            key=lambda row: (row.event_time.ticks, row.revision),
        )
        if visible is None:
            counts["no release yet"] += 1
        elif visible.event_id != hindsight.event_id:
            counts["wrong quarter"] += 1
        elif visible.revision != hindsight.revision:
            counts["later revision"] += 1
        else:
            counts["same record"] += 1

    if counts != {
        "no release yet": 29,
        "wrong quarter": 29,
        "later revision": 119,
        "same record": 6,
    }:
        raise AssertionError(counts)
    print(f"Index and reference agree on {counts.total()} daily cutoffs.")
    print(f"Event time alone leaks on {counts.total() - counts['same record']} days.")
    for reason, days in counts.items():
        print(f"  {days:3}  {reason}")


def replay_update(rows: list[Revision], history: History) -> None:
    # The same release updated two distinct quarters. A single cutoff at
    # publication time cannot answer a question restricted to Q1.
    published = seconds("2025-09-25T12:30:00Z")
    print("\n2025-09-25 UTC     12:29:59    12:30:00")
    for quarter, end, expected in (
        ("2025Q1", "2025-03-31T23:59:59Z", ((3, -50), (4, -60))),
        ("2025Q2", "2025-06-30T23:59:59Z", ((2, 330), (3, 380))),
    ):
        line = f"{quarter:15}"
        for known_at, (revision, bp) in zip(
            (published - 1, published), expected, strict=True
        ):
            pos = history.lookup(SERIES, seconds(end), known_at)
            if pos is None:
                raise AssertionError((quarter, known_at, "missing match"))
            row = rows[pos]
            if row.value != bp or (row.event_id, row.revision) != (quarter, revision):
                raise AssertionError((quarter, known_at, row))
            line += f"{row.value / 100:+11.1f}%"
        print(line)


def check_all_orders(rows: list[Revision]) -> None:
    """Check every ordering of the seven rows, including the two simultaneous updates."""
    if len(rows) != 7:
        raise ValueError("factorial check limited to the seven-row fixture")
    events = sorted({r.event_time.ticks + d for r in rows for d in (-1, 0)})
    arrivals = sorted(
        {r.available_at.ticks + d for r in rows if r.available_at for d in (-1, 0)}
    )
    probes = [(t, t) for t in DAILY] + list(product(events, arrivals))
    cutoffs, clocks = zip(*probes, strict=True)
    entities = [SERIES] * len(probes)

    # This fixture has one series, no deletions and distinct quarter ends.
    # A direct maximum over eligible rows suffices as an independent oracle.
    expected = [
        max(
            (
                r
                for r in rows
                if r.event_time.ticks <= end
                and r.available_at
                and r.available_at.ticks <= known
            ),
            key=lambda r: (r.event_time.ticks, r.revision),
            default=None,
        )
        for end, known in probes
    ]
    count = 0
    for order in permutations(rows):
        positions = {row: i for i, row in enumerate(order)}
        wanted = [positions[r] if r is not None else None for r in expected]
        dual = History(order, unit="s").lookup_many(entities, cutoffs, clocks)
        single = Timeline(order, unit="s").lookup_many([SERIES] * len(DAILY), DAILY)
        if dual != wanted or single != wanted[: len(DAILY)]:
            raise AssertionError(f"row order changed the result at permutation {count}")
        count += 1
    total = count * (len(probes) + len(DAILY))
    print(f"\nChecked {total:,} lookups across {count:,} input orders.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-orders", action="store_true", help="check every row order")
    args = parser.parse_args()
    data = releases()
    index = History(data, unit="s")
    audit_days(data, index)
    replay_update(data, index)
    if args.all_orders:
        check_all_orders(data)
