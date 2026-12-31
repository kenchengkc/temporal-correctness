"""Check rolling payroll gains against the endpoints of every historical vintage."""

import argparse
import json
from bisect import bisect_left
from calendar import monthrange
from datetime import UTC, datetime
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import polars as pl
from revision_index.polars import aggregate_windows


def month_ends(start: tuple[int, int], end: tuple[int, int]) -> list[datetime]:
    return [
        datetime(y, m, monthrange(y, m)[1], 23, 59, 59, tzinfo=UTC)
        for y in range(start[0], end[0] + 1)
        for m in range(1, 13)
        if start <= (y, m) <= end
    ]


# The first year supplies the baseline level for the longest (12-month) gain.
EVENTS = month_ends((1964, 1), (2024, 12))
DATES = [f"{t:%Y:%m}" for t in EVENTS]
TICKS = [int(t.timestamp()) for t in EVENTS]
ENDS = range(12, len(EVENTS))
VINTAGES = {
    f"EMPLOY{t:%y}M{t.month}": int(t.timestamp()) for t in month_ends((1965, 2), (2026, 2))
}
PANEL_SHA256 = "f63b8558c4de64d4aff58c789591014f5e8e9353462a93849487aa644678357b"


def load_levels(path: Path) -> pl.DataFrame:
    panel = (
        pl.read_excel(path, infer_schema_length=None)
        .select("DATE", *VINTAGES)
        .filter(pl.col("DATE").is_in(DATES))
    )
    digest = sha256(panel.write_csv().encode()).hexdigest()
    if digest != PANEL_SHA256:
        raise ValueError(f"EMPLOY extract changed, check historical cells (SHA-256 {digest})")
    return panel.drop("DATE")


def revisions(levels: pl.DataFrame) -> pl.DataFrame:
    """Store a month's change only when it first appears or its value changes."""
    rows = []
    previous: dict[int, int] = {}
    for version, column in enumerate(levels.get_columns()):
        # Each vintage is complete through the preceding month or our sample end.
        available = VINTAGES[column.name]
        visible = column.head(bisect_left(TICKS, available))
        if visible.null_count() or visible.len() != column.len() - column.null_count():
            raise ValueError(f"unexpected coverage in {column.name}")
        for i, (a, b) in enumerate(pairwise(visible.to_list()), 1):
            gain = b - a
            if previous.get(i) != gain:
                rows.append(("EMPLOY", DATES[i], version, TICKS[i], available, gain, False))
                previous[i] = gain
    return pl.DataFrame(
        rows,
        schema=[
            "entity",
            "event_id",
            "revision",
            "event_time",
            "available_at",
            "value",
            "deleted",
        ],
        orient="row",
    )


def replay(levels: pl.DataFrame, source: pl.DataFrame, width: int) -> pl.DataFrame:
    # The direct change L[t] - L[t-width] needs no revision log or rolling sum.
    oracle = (
        levels.select(pl.all().diff(width))
        .slice(ENDS.start)
        .with_columns(
            event_start=pl.Series([TICKS[i - width + 1] for i in ENDS]),
            event_cutoff=pl.Series(TICKS[ENDS.start :]),
        )
        .unpivot(index=["event_start", "event_cutoff"], variable_name="vintage")
        .drop_nulls()
        .with_columns(
            entity=pl.lit("EMPLOY"),
            known_at=pl.col("vintage").replace_strict(VINTAGES, return_dtype=pl.Int64),
        )
        .sort("event_cutoff", "known_at")
    )
    probes = oracle.select("entity", "event_start", "event_cutoff", "known_at")
    result = aggregate_windows(source, probes, unit="s")
    if result.height != 268_920 or not result.select(probes.columns).equals(probes):
        raise AssertionError("missing or reordered monthly probes")
    errors = result.with_columns(expected=oracle["value"]).filter(
        pl.col("window_count").ne_missing(width)
        | pl.col("window_valid").ne_missing(width)
        | pl.col("window_sum").ne_missing(pl.col("expected"))
    )
    if errors.height:
        raise AssertionError(errors.row(0, named=True))
    return result


def changes(result: pl.DataFrame) -> list[list[tuple[int, int]]]:
    """Encode only changes, as (months since first vintage, gain in thousands)."""
    grouped = result.group_by("event_cutoff", maintain_order=True).agg("window_sum")
    if grouped["event_cutoff"].to_list() != TICKS[ENDS.start :]:
        raise AssertionError("unexpected end months")
    return [
        [(i, value) for i, value in enumerate(gains) if i == 0 or value != gains[i - 1]]
        for gains in grouped["window_sum"].to_list()
    ]


def report(width: int, paths: list[list[tuple[int, int]]], windows: int) -> None:
    ever = final = returned = 0
    for path in paths:
        initial = path[0][1]
        if any(initial * x < 0 for _, x in path):
            ever += 1
            final += initial * path[-1][1] < 0
            returned += initial * path[-1][1] > 0
    print(f"{width:6}  {windows:8,}  {len(paths):6}  {ever:13}  {final:13}  {returned:8}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Path to employMvMd.xlsx")
    parser.add_argument("--html", type=Path, help="Create a new, self-contained replay")
    args = parser.parse_args()
    levels = load_levels(args.workbook)
    source = revisions(levels)
    print(f"Checked {levels.width} vintages with {source.height:,} monthly change records.")
    print("Months   Windows    Ends  Ever opposite  Opposite last  Returned")
    data = {}
    for width in (1, 3, 6, 12):
        result = replay(levels, source, width)
        paths = changes(result)
        report(width, paths, result.height)
        data[width] = paths
    if args.html:
        template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
        # Only integer keys and pairs of integers cross the script boundary.
        encoded = json.dumps(data, separators=(",", ":"))
        with Path(args.html).open("x", encoding="utf-8") as output:
            output.write(template.replace("/*PAYROLL_DATA*/", encoded))


if __name__ == "__main__":
    main()
