"""Run the offline payroll exporter on a synthetic revision without an Excel reader."""

import json
import sys
from pathlib import Path

import polars as pl
import pytest

from examples.payroll import __main__ as payroll


def test_export_retains_intermediate_reversals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Levels normally rise one unit each month. In just the second vintage
    # lower the January 1965 endpoint enough to flip even the annual gain.
    columns: dict[str, list[int | None]] = {}
    for i, name in enumerate(payroll.VINTAGES):
        levels = [
            j if j <= payroll.ENDS.start + i else None for j in range(len(payroll.TICKS))
        ]
        if i == 1:
            levels[payroll.ENDS.start] = -1
        columns[name] = levels
    monkeypatch.setattr(payroll, "load_levels", lambda _: pl.DataFrame(columns))
    dest = tmp_path / "replay.html"
    monkeypatch.setattr(sys, "argv", ["payroll", "input.xlsx", "--html", str(dest)])
    payroll.main()
    text = dest.read_text(encoding="utf-8")
    payload = text.split('<script id="data" type="application/json">')[1].split("</script>")[
        0
    ]
    data = json.loads(payload)
    assert set(data) == {"1", "3", "6", "12"}
    for key, records in data.items():
        width = int(key)
        assert len(records) == 720
        assert records[0] == [[0, width], [1, width - 13], [2, width]]
        assert records[-1] == [[0, width]]
