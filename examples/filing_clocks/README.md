# What changes when a filing timestamp becomes a date?

At 16:48 Eastern on February 25, 2025, Super Micro Computer's latest
recorded 10-Q covered **September 2024**. Moving every arrival to the start
or end of its day gives two different answers. Both miss September.

[Open the interactive replay](https://kenchengkc.github.io/temporal-correctness/filings.html) or
[download it](https://github.com/kenchengkc/temporal-correctness/raw/refs/heads/main/examples/filing_clocks/replay.html)
as one offline file. Choose **Second filing**, press Tab to focus the
slider and move back one second with the left arrow. The latest period changes from December
to September. The [test](../../tests/integration/test_filing_clocks.py)
checks the recorded winner and possible row count at all 301 positions.

[![Recorded September report and the two incorrect rounded answers at 16:48](preview.png)](https://kenchengkc.github.io/temporal-correctness/filings.html)

| Period end | Document ID | Recorded arrival in New York | When it wins at 16:48 |
| --- | ---: | --- | --- |
| 2024-03-31 | 2223 | May 3, 2024 at 20:13:15 | End-of-day assumption |
| 2024-09-30 | 2221 | Feb 25, 2025 at 16:47:28 | Recorded timestamps |
| 2024-12-31 | 2220 | Feb 25, 2025 at 16:49:29 | Midnight assumption |

The SEC indexes show the two acceptance times for the
[September](https://www.sec.gov/Archives/edgar/data/1375365/000137536525000005/0001375365-25-000005-index.htm)
and [December](https://www.sec.gov/Archives/edgar/data/1375365/000137536525000006/0001375365-25-000006-index.html)
reports. Keeping only the dates makes **all three** documents possible
winners. The [three-row test](../../tests/integration/test_filing_clocks.py)
checks each claim with exact and whole-day bounds.

## Replay the experiment

From the repository root, install the [Polars extra](../../docs/joins.md#try-it).
Download the public Financial Document Retrieval Engine (FDRE) snapshot once.
The replay runs offline and verifies the decompressed CSV against
[FDRE's digest](https://github.com/kenchengkc/the-financial-document-retrieval-engine/blob/6904fd7751f1cc1724fac78a2a2a3c14107598e3/src/fdre/research/hu5_filing_snapshot.py).

```sh
data=$(mktemp -d)
repo=https://raw.githubusercontent.com/kenchengkc/the-financial-document-retrieval-engine
commit=6904fd7751f1cc1724fac78a2a2a3c14107598e3
file=hu5_filings_20260907.csv.gz
curl -fsSL "$repo/$commit/src/fdre/research/$file" -o "$data/$file"
python -m examples.filing_clocks "$data/$file"
```

The snapshot has 5,701 filings from 250 issuers. We query each distinct
issuer, form and local arrival date once per clock time. The two 10-Qs
above share a date, leaving 5,700 probes per time. A Python scan picks
the latest eligible period using the recorded arrivals. We count a
disagreement whenever a rounded clock selects a different document ID,
including a change to or from no match.

| Probe time in New York | Probes | Midnight disagreements | End-of-day disagreements |
| --- | ---: | ---: | ---: |
| 09:30 | 5,700 | 5,044 | 656 |
| 16:00 | 5,700 | 3,268 | 2,432 |
| 16:48 | 5,700 | 1,454 | 4,247 |

The last row sums to 5,701 because **both** assumptions miss one probe.
We chose 16:48 to expose that case. With exact bounds, the audit confirms
all 17,100 recorded claims. Allowing each arrival to occur independently
from 00:00:00 through 23:59:59 local time makes each claim ambiguous.
At each clock time, 500 probes allow one filing or no match, 5,199 allow
two filings and one allows three.

## Scope

Period ends are date labels represented at local midnight. Each issuer
and form has at most one record per period. This snapshot has no amendments.
We use the New York calendar date of `available_at`, which equals `accepted_at`
throughout the snapshot. The CSV contains no official filing dates or
measurements of dissemination or indexing time. [SEC guidance](https://www.sec.gov/submit-filings/filer-support-resources/how-do-i-guides/determine-status-my-filing)
explains how dissemination can follow acceptance on a later date.

This experiment measures the effect of discarding recorded time on
arrival days. It cannot establish actual intraday availability, leakage in
a production system or the error rate across all dates.

## When two clocks disagree

A second check keeps the timestamp precision and varies its source.
For Progressive (PGR), six filings in this snapshot also appeared in
the SEC's [recent submissions](https://data.sec.gov/submissions/CIK0000080661.json)
when checked on December 29, 2026 UTC. We retained just those accession
numbers and acceptance timestamps in [pgr.json](pgr.json). Five agree
exactly. One changes the answer at 09:30 Eastern on May 4, 2026.

| Clock for accession 0000080661-26-000177 | UTC | New York | Latest 10-Q at 09:30 in the snapshot |
| --- | --- | --- | --- |
| Frozen `available_at` | 09:59:40 | 05:59:40 | Document 718, March 2026 |
| SEC `acceptanceDateTime` | 13:59:40 | 09:59:40 | No match |

The [filing index](https://www.sec.gov/Archives/edgar/data/80661/000008066126000177/0000080661-26-000177-index.htm)
shows 09:59:40. The four-hour difference is consistent with a local time
being labeled UTC. We do not have the original ingestion response, so
the cause is unresolved. Shifting every timestamp would break the five
agreements.

The [audit](../../docs/bounds.md) uses the earlier and later readings as
endpoints for each filing. The claim that 718 won at 09:30 is ambiguous.
This tests sensitivity to reported times. It supplies no guarantee that
the document was actually usable within those bounds. Older quarterly
reports missing from this snapshot cannot become candidates.

The replay above uses the small saved excerpt. To check a new copy of the
SEC submissions JSON, append `--submissions CIK0000080661.json` to the
Python command. The comparison joins by accession number and requires
the six records. The live recent history can roll forward.
