"""Render the published MiniLM rankings offline with the current viewer."""

import gzip
import json
import sys
from pathlib import Path

from revision_index.replay import Report, render_html


def load_report() -> Report:
    with gzip.open(Path(__file__).with_name("report.json.gz"), "rt", encoding="utf-8") as f:
        report: Report = json.load(f)
    return report


if __name__ == "__main__":
    sys.stdout.buffer.write(render_html(load_report()).encode("utf-8"))
