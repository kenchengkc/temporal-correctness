"""Check the coverage and counts in the published exhaustive runs without replaying them."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
SHARD = 1 << 20
# Five distinct cutoffs. Some are tested with multiple scoring directions.
CUTOFFS = [-2] + [-1] * 3 + [0] * 3 + [1] * 3 + [2] * 2


def _live_count(prefix: int, free: int, cutoff: int) -> int:
    """High octal digits fix recent releases, low digits vary independently."""
    pairs = min(3, max(0, cutoff + 2))  # release times -1, 0, 1
    for digit in f"{prefix:o}":
        state = int(digit)
        if 2 <= state < 2 + 2 * pairs:
            return 8**free if state % 2 == 0 else 0
    # Of 8 states, 2 * pairs are known and released. Histories with
    # a released winner split equally into live and deleted by symmetry.
    return int((8**free - (8 - 2 * pairs) ** free) // 2)


def _expected(start: int, end: int, free: int) -> tuple[int, int]:
    block = 8**free
    assert start % block == end % block == 0
    rows = hits = 0
    for prefix in range(start // block, end // block):
        fixed = sum(d != "0" for d in f"{prefix:o}")
        rows += fixed * block + 7 * free * (block // 8)
        hits += sum(_live_count(prefix, free, tick) for tick in CUTOFFS)
    return rows, hits


def test_count_formula_matches_small_independent_run() -> None:
    start, end = 64, 960
    stats = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-m",
                "checks.exhaustive_disk",
                "--slots",
                "4",
                "--start",
                str(start),
                "--end",
                str(end),
                "--group",
                "47",
            ]
        )
    )
    assert _expected(start, end, 2) == (stats["rows"], stats["returned_hits"])


@pytest.mark.parametrize(
    ("name", "slots", "size"),
    [("disk-exhaustive", 9, 2048), ("disk-staged", 8, 16384)],
)
def test_published_shards(name: str, slots: int, size: int) -> None:
    lines = (ROOT / f"{name}.jsonl").read_bytes().splitlines()
    assert len(lines) * SHARD == 8**slots
    for i, line in enumerate(lines):
        row = json.loads(line)
        assert (row["slots"], row["group"]) == (slots, size)
        assert (row["start"], row["end"]) == (i * SHARD, (i + 1) * SHARD)
        assert row["archives"] * size == row["histories"] == SHARD
        assert row["ranked_lists"] == row["archives"] * len(CUTOFFS)
        assert row["id_cutoff_pairs"] == SHARD * len(CUTOFFS)
        assert (row["rows"], row["returned_hits"]) == _expected(row["start"], row["end"], 6)
        for digest in ("input_sha256", "result_sha256"):
            assert re.fullmatch("[0-9a-f]{64}", row[digest])
