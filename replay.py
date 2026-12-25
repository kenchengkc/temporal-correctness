"""Replay a hand-checked correction and isolate the rows behind a wrong answer."""

import argparse
from dataclasses import replace
from itertools import combinations
from time import gmtime, strftime

from temporal_correctness import Match, Revision, Timestamp, historical_join


def at(minute: int) -> Timestamp:
    """UTC, 16:MM on 1970-01-01."""
    return Timestamp(16 * 3600 + minute * 60, "s")


CORRECTION = (
    Revision("ABC", "E1", 1, at(0), at(1), 101),
    Revision("ABC", "E1", 2, at(0), at(15), 109),
    Revision("XYZ", "E2", 1, at(4), at(4), 202),
)

# Hand-checked answers in preference order. If a row is removed, skip its answer.
FIRST = (CORRECTION[0], Match("E1", 1, 101))
SECOND = (CORRECTION[1], Match("E1", 2, 109))
CASES = ((0, ()), (5, (FIRST,)), (15, (SECOND, FIRST)))


def describe(match: Match | None) -> str:
    if match is None:
        return "no match"
    return f"{match.event_id} r{match.revision} value {match.value}"


def clock(time: Timestamp | None) -> str:
    return strftime("%H:%M", gmtime(time.ticks)) if time else "unknown"


def replay_case(
    minute: int, answers: tuple[tuple[Revision, Match], ...], *, event_time_only: bool
) -> bool:
    cutoff = at(minute)

    def compare(rows: tuple[Revision, ...]) -> tuple[Match | None, Match | None]:
        expected = next((match for row, match in answers if row in rows), None)
        if event_time_only:
            rows = tuple(replace(row, available_at=row.event_time) for row in rows)
        return expected, historical_join(rows, "ABC", cutoff).match

    expected, actual = compare(CORRECTION)
    passed = expected == actual
    print(
        f"{'PASS' if passed else 'FAIL'}  ABC {clock(cutoff)} UTC  "
        f"expected {describe(expected)}  got {describe(actual)}"
    )
    if not passed:
        smallest = next(
            rows
            for size in range(len(CORRECTION) + 1)
            for rows in combinations(CORRECTION, size)
            if compare(rows) == (expected, actual)
        )
        count = len(smallest)
        print(f"  Smallest failing input ({count} row{'s' if count != 1 else ''})")
        for row in smallest:
            print(
                f"    {row.entity} {row.event_id} r{row.revision}  "
                f"event {clock(row.event_time)}  available {clock(row.available_at)}  "
                f"value {row.value}"
            )
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--event-time-only",
        action="store_true",
        help="deliberately treat revisions as available at event time",
    )
    args = parser.parse_args()
    results = [
        replay_case(minute, answers, event_time_only=args.event_time_only)
        for minute, answers in CASES
    ]
    raise SystemExit(0 if all(results) else 1)
