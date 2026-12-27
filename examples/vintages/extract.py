"""Rebuild gdp.csv on stdout from the first page of six archived BEA PDFs."""

import csv
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from urllib.request import urlopen

ARCHIVE = "https://www.bea.gov/sites/default/files"
EDT = timezone(timedelta(hours=-4))
QUARTERS = {1: ("first", "2025-03-31T23:59:59Z"), 2: ("second", "2025-06-30T23:59:59Z")}


def first_page(url: str) -> str:
    with urlopen(url, timeout=30) as source:
        page = subprocess.run(
            ["pdftotext", "-layout", "-f", "1", "-l", "1", "-", "-"],
            input=source.read(),
            stdout=subprocess.PIPE,
            check=True,
        )
    return " ".join(page.stdout.decode().split())


def growth(text: str, pattern: str) -> int:
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"Unrecognized growth statement for {pattern}")
    direction, magnitude = match.groups()
    bp = Decimal(magnitude) * 100
    if int(bp) != bp:
        raise ValueError(f"Fractional basis points in {magnitude}")
    return int(bp) if direction == "increased" else -int(bp)


def main() -> None:
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["quarter", "revision", "event_time", "published_at", "change_bp", "source"])
    for q, (ordinal, end) in QUARTERS.items():
        for revision, stage in enumerate(("adv", "2nd", "3rd"), start=1):
            month = 3 * q + revision
            url = f"{ARCHIVE}/2025-{month:02}/gdp{q}q25-{stage}.pdf"
            text = first_page(url)
            header = re.search(
                r"EMBARGOED UNTIL RELEASE AT (\d+:\d+) a\.m\. EDT, (\w+, \w+ \d+, 2025)", text
            )
            if not header:
                raise ValueError(f"Unrecognized release time at {url}")
            local = datetime.strptime(" ".join(header.groups()), "%H:%M %A, %B %d, %Y")
            utc = local.replace(tzinfo=EDT).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            if month == 9:
                # The Q2 third estimate also includes the annual update to Q1.
                revised = growth(
                    text,
                    r"In the first quarter, real GDP (increased|decreased) "
                    r"([\d.]+) percent \(revised\)",
                )
                out.writerow(["2025Q1", 4, QUARTERS[1][1], utc, revised, url])
            rate = growth(
                text,
                r"Real gross domestic product \(GDP\) (increased|decreased) "
                rf"at an annual rate of ([\d.]+) percent in the {ordinal} quarter of 2025",
            )
            out.writerow([f"2025Q{q}", revision, end, utc, rate, url])


if __name__ == "__main__":
    main()
