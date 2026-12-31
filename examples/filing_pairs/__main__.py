"""Check the prior filing chosen for each labeled FDRE 10-Q and 10-K."""

import argparse
import csv
import gzip
import hashlib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from revision_index import History, Revision, Timestamp
from revision_index.polars import FrameIndex

DAY = 86_400
FILINGS = "cb31480e8d6b7185624fc0f8f6bb43b6263793bb550cb653ba0a8ffed0844a44"
PAIRS = "ecb30d44565932506bcad167b1f927cb04e6bf140833d8b22bba5864472960c5"


def read_csv(path: Path, digest: str) -> list[dict[str, str]]:
    data = gzip.decompress(path.read_bytes())
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path} does not match the frozen FDRE snapshot")
    return list(csv.DictReader(data.decode("utf-8").splitlines()))


def filing(row: dict[str, str]) -> Revision:
    period = datetime.fromisoformat(row["period_end_date"]).replace(tzinfo=UTC)
    available = datetime.fromisoformat(row["available_at"])
    return Revision(
        f"{row['cik']}:{row['form_type']}",
        row["document_id"],
        1,
        Timestamp(int(period.timestamp()), "s"),
        Timestamp(int(available.timestamp()), "s"),
    )


def check_tolerance(
    rows: list[Revision], queries: list[tuple[str, int, int, int]], expected: list[int | None]
) -> None:
    source = pl.DataFrame(
        {
            "entity": [row.entity for row in rows],
            "event_id": [row.event_id for row in rows],
            "event_time": [row.event_time.ticks for row in rows],
            "available_at": [
                row.available_at.ticks if row.available_at else None for row in rows
            ],
            "revision": [row.revision for row in rows],
            "value": pl.Series([None] * len(rows), dtype=pl.Int64),
            "deleted": [row.deleted for row in rows],
        }
    )
    probes = pl.DataFrame(
        queries, schema=["entity", "target", "event_cutoff", "known_at"], orient="row"
    )
    results = FrameIndex(source, unit="s").join_nearest(probes, tolerance=7 * DAY)
    if results["source_row"].to_list() != expected:
        raise AssertionError("tolerance disagrees with the recorded quarterly offsets")
    print(
        f"Seven-day tolerance left {results['source_row'].null_count():,} quarters unmatched."
    )


def replay(directory: Path) -> None:
    data = read_csv(directory / "hu5_filings_20260907.csv.gz", FILINGS)
    pairs = read_csv(directory / "hu5_risk_changes_20260907.csv.gz", PAIRS)
    rows = [filing(row) for row in data]
    history = History(rows, unit="s")
    position = {row.event_id: i for i, row in enumerate(rows)}
    counts: Counter[str] = Counter()
    offsets: list[int] = []
    queries = []
    within_week = []

    for pair in pairs:
        current = rows[position[pair["document_id"]]]
        expected = position[pair["prior_document_id"]]
        prior = rows[expected]
        if current.available_at is None or prior.available_at is None:
            raise ValueError(f"Missing filing time in pair for {current.event_id}")
        known = current.available_at.ticks
        period = current.event_time.ticks
        cutoff = period - 1  # The prior period must end strictly earlier.
        quarterly = current.entity.endswith(":10-Q")
        target = period - 365 * DAY if quarterly else cutoff

        # The winner at the decision must also win when it first becomes visible.
        release = prior.available_at.ticks
        for at in (known, release):
            pos = history.nearest(current.entity, target, event_cutoff=cutoff, known_at=at)
            if pos != expected:
                actual = rows[pos].event_id if pos is not None else None
                raise AssertionError(
                    f"{current.event_id} at {at}: expected {prior.event_id}, got {actual}"
                )
        before = history.nearest(
            current.entity, target, event_cutoff=cutoff, known_at=release - 1
        )
        if before == expected:
            raise AssertionError(f"{prior.event_id} visible before release")

        if quarterly:
            offsets.append((prior.event_time.ticks - target) // DAY)
            queries.append((current.entity, target, cutoff, known))
            within_week.append(expected if abs(offsets[-1]) <= 7 else None)
            latest = history.lookup(current.entity, cutoff, known)
            backward = history.lookup(current.entity, target, known)
            if latest != expected:
                counts["latest"] += 1
            if backward is None:
                counts["missing"] += 1
            elif backward != expected:
                counts["different"] += 1

    check_tolerance(rows, queries, within_week)
    print(f"Matched all {len(pairs):,} labeled pairs from {len(rows):,} filings.")
    print("Checked every prior at release and one second earlier.")
    print(f"Of {len(offsets):,} quarterly comparisons:")
    print(f"  Latest earlier quarter disagreed on {counts['latest']:,}.")
    print(
        f"  Backward at target found no filing for {counts['missing']:,} "
        f"and a different one for {counts['different']:,}."
    )
    print("Quarterly offsets in days (prior period end minus target):")
    for group in ([d for d in offsets if abs(d) <= 7], [d for d in offsets if abs(d) > 7]):
        print(f"  {len(group):,} pairs from {min(group):+} to {max(group):+}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="directory containing both FDRE CSV.gz files"
    )
    replay(parser.parse_args().directory)
