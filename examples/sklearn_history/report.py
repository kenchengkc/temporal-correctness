"""Inspect the saved Faiss run without downloading a model."""

import argparse
import gzip
import json
import sys
from pathlib import Path

from revision_index.replay import Report, backfill, render_html


def load_report(release: str | None = None) -> Report:
    with gzip.open(Path(__file__).with_name("report.json.gz"), "rt", encoding="utf-8") as f:
        report: Report = json.load(f)
    if release is not None:
        panel = [q for q in report["queries"] if q["snapshot"] == release]
        if not panel:
            raise ValueError(f"unknown release {release!r}")
        report["queries"] = panel
        report["backfill"] = list(backfill(panel))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", help="limit the report and plan to one release")
    try:
        report = load_report(parser.parse_args().release)
    except ValueError as exc:
        parser.error(str(exc))
    sys.stdout.buffer.write(render_html(report).encode("utf-8"))
