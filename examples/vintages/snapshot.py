"""Refresh the native lookup results embedded in docs/replay.html."""

import argparse
import csv
import json
from pathlib import Path

from revision_index import History

from .__main__ import SERIES, releases

HERE = Path(__file__).resolve().parent
DEMO = HERE.parents[1] / "docs" / "replay.html"


def snapshot() -> str:
    data = releases()
    index = History(data, unit="s")
    with (HERE / "gdp.csv").open(encoding="utf-8", newline="") as f:
        sources = [row["source"] for row in csv.DictReader(f)]
    rows = []
    for r, url in zip(data, sources, strict=True):
        if r.available_at is None or not url.startswith("https://www.bea.gov/"):
            raise ValueError(f"Missing release or invalid BEA source for {r.event_id}")
        rows.append(
            dict(
                quarter=r.event_id,
                revision=r.revision,
                at=r.available_at.ticks,
                bp=r.value,
                source=url,
            )
        )

    dates = sorted({r.available_at.ticks for r in data if r.available_at})
    caps = []
    for quarter, end in sorted({(r.event_id, r.event_time.ticks) for r in data}):
        # Between arrivals visibility cannot change for a fixed event cutoff.
        # Index zero represents times strictly before the first publication.
        picks = [index.lookup(SERIES, end, t) for t in [dates[0] - 1, *dates]]
        for i, t in enumerate(dates):
            if index.lookup(SERIES, end, t - 1) != picks[i]:
                raise AssertionError((quarter, t, "pre-release result disagrees"))
        # This fixture has no tombstones. Ignoring publication time chooses
        # the final sampled revision of the newest eligible quarter.
        naive = max(
            (i for i, r in enumerate(data) if r.event_time.ticks <= end),
            key=lambda i: (data[i].event_time.ticks, data[i].revision),
        )
        if picks[-1] != naive or picks[0] is not None:
            raise AssertionError(f"unexpected visibility for {quarter}")
        caps.append(dict(quarter=quarter, end=end, picks=picks, naive=naive))
    if [e["quarter"] for e in caps] != ["2025Q1", "2025Q2"] or len(dates) != 6:
        raise ValueError("The demo illustrates the six BEA releases for 2025 Q1 and Q2")
    payload = json.dumps(dict(rows=rows, dates=dates, caps=caps), indent=2)
    return payload.replace("<", r"\u003c")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the snapshot is stale")
    args = parser.parse_args()
    html = DEMO.read_text(encoding="utf-8")
    tag = '<script id="snapshot" type="application/json">'
    before, start, rest = html.partition(tag)
    _, end, after = rest.partition("</script>")
    if not start or not end or tag in after:
        raise ValueError("Expected one snapshot script in the HTML")
    refreshed = f"{before}{start}\n{snapshot()}\n{end}{after}"
    if refreshed != html:
        if args.check:
            raise SystemExit("Stale snapshot. Run python -m examples.vintages.snapshot")
        DEMO.write_text(refreshed, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
