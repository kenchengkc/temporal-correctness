"""Use the same feature table from the API and the actual command line."""

import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
from revision_index.audit import audit

REASONS = [
    "ok",
    "non_winner",
    "late_release",
    "missing_match",
    "future_event",
    "unknown_revision",
    "unknown_availability",
    "tombstone",
    "ok",
    "ok",
]


def inputs() -> tuple[pl.DataFrame, pl.DataFrame]:
    source = pl.DataFrame(
        {
            "entity": ["A"] * 5,
            "event_id": ["E", "E", "F", "F", "F"],
            "revision": [1, 2, 1, 2, 3],
            "event_time": [0, 0, 4, 4, 4],
            "available_at": [1, 2, 4, 8, None],
            "deleted": [False, False, False, True, False],
            "value": [11, 11, None, None, None],
        }
    )
    claims = pl.DataFrame(
        {
            "entity": ["A"] * len(REASONS),
            "event_cutoff": [0, 0, 0, 3, 3, 9, 9, 9, 9, -1],
            "known_at": [1, 2, 1, 3, 9, 9, 9, 9, 6, 0],
            "used_event_id": ["E", "E", "E", None, "F", "F", "F", "F", "F", None],
            "used_revision": [1, 1, 2, None, 1, 7, 3, 2, 1, None],
        }
    )
    return source, claims


def test_reasons_and_null_payloads() -> None:
    source, claims = inputs()
    result = audit(pl.concat([source, source]), claims, unit="us")
    assert result["audit_status"].to_list() == REASONS
    assert result["source_row"].to_list() == [0, 1, 0, 1, 1, 1, 1, 1, 2, None]
    assert result.select(claims.columns).equals(claims)
    assert result["match_value"][8] is None  # a genuine null match
    assert result["used_available_at"][2] == 2
    assert result["used_event_time"][4] == 4
    assert audit(source, claims.clear(), unit="us").is_empty()
    assert audit(source.clear(), claims, unit="us")["audit_status"][0] == "unknown_revision"


def test_single_clock_datetime_and_unsigned_revision() -> None:
    source, claims = inputs()
    ns = pl.Datetime("ns", "UTC")
    source = source.with_columns(
        pl.col("event_time", "available_at").cast(ns),
        pl.col("revision").cast(pl.UInt64),
    )
    claims = claims.drop("known_at").with_columns(pl.col("event_cutoff").cast(ns))
    result = audit(source, claims, unit="ns")
    assert result["audit_status"][0] == "late_release"
    assert result["audit_status"][8] == "non_winner"
    assert result["used_available_at"].dtype == ns
    with pytest.raises(ValueError, match="null together"):
        audit(source, claims.with_columns(pl.lit("F").alias("used_event_id")), unit="ns")
    with pytest.raises(ValueError, match="already exist"):
        audit(source, result, unit="ns")


def test_real_cli_exit_codes_and_no_overwrite(tmp_path: Path) -> None:
    source, claims = inputs()
    rows, used, out = (tmp_path / f"{name}.parquet" for name in ["rows", "used", "out"])
    source.write_parquet(rows)
    claims.write_parquet(used)
    cmd = [sys.executable, "-m", "revision_index.audit", str(rows), str(used), "--unit", "s"]
    failing = subprocess.run([*cmd, "--out", str(out)], capture_output=True, text=True)
    assert failing.returncode == 1, failing.stderr
    assert json.loads(failing.stdout)["mismatches"] == 7
    assert pl.read_parquet(out)["audit_status"].to_list() == REASONS
    before = out.read_bytes()
    claims.head(1).write_parquet(used)
    passing = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert json.loads(passing.stdout) == {"rows": 1, "mismatches": 0, "status": {"ok": 1}}
    assert subprocess.run([*cmd, "--out", str(out)], capture_output=True).returncode == 2
    assert out.read_bytes() == before
