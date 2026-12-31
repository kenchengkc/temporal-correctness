"""Bounded release audits must classify source identities, even for equal values."""

import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
from revision_index.audit import audit
from revision_index.bounds import audit_bounds


def inputs() -> tuple[pl.DataFrame, pl.DataFrame]:
    source = pl.DataFrame(
        {
            "entity": ["A", "A", "A", "B"],
            "event_id": ["a", "b", "b", "b"],
            "revision": [1, 1, 2, 1],
            "event_time": [0, 1, 1, 2],
            "earliest": [1, 2, 3, 0],
            "latest": [1, 3, 4, 0],
            "value": [1, 1, 1, 2],
            "deleted": [False, False, True, False],
        }
    )
    claims = pl.DataFrame(
        {
            "entity": ["A", "A", "A", "A", "A", "A", "B", "C"],
            "event_cutoff": [1, 0, 1, 1, 1, 1, 2, 2],
            "known_at": [2, 3, 4, 0, 3, 3, 2, 2],
            "used_event_id": ["a", "a", "b", None, "b", "b", "b", None],
            "used_revision": [1, 1, 1, None, 1, 2, 1, None],
        }
    )
    return source, claims


def test_cli_requires_certainty_and_preserves_evidence(tmp_path: Path) -> None:
    source, claims = inputs()
    paths = [tmp_path / f"{stem}.parquet" for stem in ("source", "claims", "audit")]
    source.write_parquet(paths[0])
    claims.write_parquet(paths[1])
    command = [
        sys.executable,
        "-m",
        "revision_index.audit",
        *map(str, paths[:2]),
        "--unit",
        "s",
        "--bounds",
    ]
    out = [*command, "--out", str(paths[2])]
    run = subprocess.run(out, capture_output=True, text=True)
    assert run.returncode == 1, run.stderr
    assert json.loads(run.stdout) == {
        "rows": 8,
        "status": {"impossible": 2, "ambiguous": 2, "certain": 4},
    }
    result = pl.read_parquet(paths[2])
    assert result.select(claims.columns).equals(claims)
    assert result["possible_rows"].to_list() == [2, 1, 1, 0, 2, 2, 1, 0]
    assert result["no_match_possible"].to_list() == [
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
    ]
    claims.tail(2).write_parquet(paths[1])
    assert subprocess.run(command, capture_output=True).returncode == 0
    assert subprocess.run(out, capture_output=True).returncode == 2
    assert pl.read_parquet(paths[2]).equals(result)


def test_exact_times_agree_with_lineage_audit_even_for_no_match() -> None:
    source, claims = inputs()
    for clock in ("earliest", "latest"):
        exact = source.with_columns(available_at=pl.col(clock))
        bounded = source.with_columns(earliest=pl.col(clock), latest=pl.col(clock))
        result = audit_bounds(bounded, claims, unit="ns")
        expected = audit(exact, claims, unit="ns")
        assert (result["audit_status"] == "certain").equals(expected["audit_status"] == "ok")
        assert result["no_match_possible"].equals(expected["source_row"].is_null())
        assert result["possible_rows"].to_list() == [
            int(p is not None) for p in expected["source_row"]
        ]
        assert "ambiguous" not in result["audit_status"]


def test_nanoseconds_unsigned_claims_and_null_payloads() -> None:
    ns = pl.Datetime("ns", "UTC")
    source, claims = inputs()
    rows = (
        source.head(1)
        .with_columns(
            revision=pl.lit(2**64 - 1, pl.UInt64),
            value=pl.lit(None, pl.Int64),
            earliest=pl.lit(2, pl.Int64),
            latest=pl.lit(3, pl.Int64),
        )
        .with_columns(pl.col("event_time", "earliest", "latest").cast(ns))
    )
    probes = (
        claims.head(3)
        .drop("known_at")
        .with_columns(
            event_cutoff=pl.Series([1, 2, 3], dtype=pl.Int64).cast(ns),
            used_event_id=pl.lit("a"),
            used_revision=pl.lit(2**64 - 1, pl.UInt64),
        )
    )
    result = audit_bounds(pl.concat([rows, rows]), probes, unit="ns")
    assert result["audit_status"].to_list() == ["impossible", "ambiguous", "certain"]
    assert result["possible_rows"].to_list() == [0, 1, 1]
    assert result["no_match_possible"].to_list() == [True, True, False]
    assert result.select(probes.columns).equals(probes)


def test_validation_even_with_empty_or_unrelated_claims() -> None:
    source, claims = inputs()
    with pytest.raises(ValueError, match="earliest exceeds latest at row 0"):
        audit_bounds(
            source.with_columns(earliest=pl.lit(8, pl.Int64)), claims.clear(), unit="s"
        )
    with pytest.raises(ValueError, match="conflicting copies"):
        audit_bounds(
            pl.concat([source, source.tail(1).with_columns(latest=pl.lit(5, pl.Int64))]),
            claims.head(1),
            unit="s",
        )
    with pytest.raises(ValueError, match="null together"):
        audit_bounds(source, claims.with_columns(used_event_id=pl.lit("a")), unit="s")
    with pytest.raises(ValueError, match="cannot be negative"):
        audit_bounds(source.with_columns(revision=pl.lit(-1, pl.Int64)), claims, unit="s")
    with pytest.raises(ValueError, match="earliest"):
        audit_bounds(source.with_columns(earliest=pl.lit(None, pl.Int64)), claims, unit="s")
    with pytest.raises(TypeError, match="event_time"):
        audit_bounds(
            source.with_columns(pl.col("event_time").cast(pl.Datetime("us"))),
            claims,
            unit="us",
        )
    with pytest.raises(TypeError, match="known_at"):
        audit_bounds(
            source,
            claims.with_columns(pl.col("known_at").cast(pl.Datetime("ns", "UTC"))),
            unit="ns",
        )
    result = audit_bounds(source.clear(), claims, unit="s")
    assert result["audit_status"].to_list().count("certain") == 2
    with pytest.raises(ValueError, match="already exist"):
        audit_bounds(source, result, unit="s")
    assert audit_bounds(source, claims.clear(), unit="s").schema == result.schema
