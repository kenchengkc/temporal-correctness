import gzip
from pathlib import Path

import polars as pl
import pytest
from revision_index.bounds import audit_bounds

from examples.filing_clocks.__main__ import frames, replay


def smci() -> list[dict[str, str]]:
    return [
        {
            "cik": "0001375365",
            "form_type": "10-Q",
            "document_id": doc,
            "period_end_date": period,
            "available_at": recorded,
        }
        for doc, period, recorded in [
            ("2220", "2024-12-31", "2025-02-25 21:49:29+00:00"),
            ("2221", "2024-09-30", "2025-02-25 21:47:28+00:00"),
            ("2223", "2024-03-31", "2024-05-04 00:13:15+00:00"),
        ]
    ]


def test_midnight_and_end_of_day_both_miss_the_september_quarter() -> None:
    rows, claims = frames(smci())
    assert len(rows) == 3
    # The first filing crossed midnight UTC but arrived on May 3 in New York.
    assert claims["day"].unique().sort().cast(pl.String).to_list() == [
        "2024-05-03",
        "2025-02-25",
    ]
    assert claims.select("used_event_id", "midnight", "end_of_day").rows() == [
        (None, "2223", None),
        (None, "2223", None),
        (None, "2223", None),
        ("2223", "2220", "2223"),
        ("2223", "2220", "2223"),
        ("2221", "2220", "2223"),
    ]


def test_filing_snapshot_is_verified_before_use(tmp_path: Path) -> None:
    source = tmp_path / "filings.csv.gz"
    source.write_bytes(gzip.compress(b"changed"))
    with pytest.raises(ValueError, match="snapshot"):
        replay(source)


def test_all_three_reports_are_possible_but_only_one_matches_the_recorded_clock() -> None:
    rows, claims = frames(smci())
    intraday = claims.tail(1)
    probes = pl.concat(
        [intraday.with_columns(used_event_id=pl.lit(doc)) for doc in ("2223", "2221", "2220")]
    )
    daily = audit_bounds(rows, probes, unit="s")
    assert daily["possible_rows"].to_list() == [3, 3, 3]
    assert daily["no_match_possible"].to_list() == [False, False, False]
    assert daily["audit_status"].to_list() == ["ambiguous"] * 3

    exact = rows.with_columns(earliest=pl.col("recorded"), latest=pl.col("recorded"))
    result = audit_bounds(exact, probes, unit="s")
    assert result["audit_status"].to_list() == ["impossible", "certain", "impossible"]


def test_conflicting_acceptance_clocks_do_not_justify_a_blanket_shift() -> None:
    from examples.filing_clocks.__main__ import PGR_SUBMISSIONS, compare_sources

    records = [
        {
            "cik": "0000080661",
            "form_type": "10-Q",
            "document_id": doc,
            "period_end_date": period,
            "available_at": at,
            "accession_number": accession,
        }
        for doc, period, at, accession in [
            ("718", "2026-03-31", "2026-05-04 09:59:40+00:00", "0000080661-26-000177"),
            ("3098", "2026-06-30", "2026-08-03 13:38:01+00:00", "0000080661-26-000308"),
        ]
    ]
    result = compare_sources(records, PGR_SUBMISSIONS)
    assert result.select(
        "document_id", "difference_s", "at_open_snapshot", "at_open_sec", "audit_status"
    ).rows() == [
        ("718", 14400, "718", None, "ambiguous"),
        ("3098", 0, "718", "718", "certain"),
    ]
    records[1]["accession_number"] = "missing"
    with pytest.raises(ValueError, match="missing"):
        compare_sources(records, PGR_SUBMISSIONS)


def test_offline_replay_at_every_slider_position() -> None:
    import json
    import re
    from datetime import date, datetime, time

    from examples.filing_clocks.__main__ import tick

    demo = Path(__file__).parents[2] / "examples/filing_clocks/replay.html"
    match = re.search(
        r'<script type="application/json" id="reports">(.*?)</script>',
        demo.read_text(encoding="utf-8"),
        re.S,
    )
    assert match is not None
    reports = json.loads(match[1])
    rows, _ = frames(smci())
    start = tick(date(2025, 2, 25), time(16, 46))
    releases = [
        (record["id"], int(datetime.fromisoformat(record["released"]).timestamp()))
        for record in reports
    ]
    assert releases == rows.sort("event_time").select("event_id", "recorded").rows()
    times = range(start, start + 301)
    claims = pl.DataFrame(
        {
            "entity": ["0001375365:10-Q"] * len(times),
            "event_cutoff": times,
            "used_event_id": [
                next(doc for doc, at in reversed(releases) if at <= cutoff)
                for cutoff in times
            ],
            "used_revision": [1] * len(times),
        }
    )
    exact = rows.with_columns(earliest=pl.col("recorded"), latest=pl.col("recorded"))
    assert (
        audit_bounds(exact, claims, unit="s")["audit_status"].to_list() == ["certain"] * 301
    )
    assert audit_bounds(rows, claims, unit="s")["possible_rows"].to_list() == [3] * 301
