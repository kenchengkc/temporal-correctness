# Which filing belongs in a year-over-year comparison?

Apple's March 28, 2026 quarter illustrates why a backward join can miss
the comparison. The target date is March 28, 2025, but Apple's comparable
quarter ended **one day later**. All three filings below were public by
the time Apple filed its March 2026 report.

| Rule | Apple quarter selected | Agreements with 1,130 recorded 10-Q pairs |
| --- | --- | ---: |
| Latest earlier quarter | Dec 27, 2025 | 151 |
| Latest quarter on or before the target | Dec 28, 2024 | 698 |
| Nearest to the target among earlier periods | Mar 29, 2025 | 1,130 |

The second rule returned no filing for 325 pairs and a different filing
for 107. All three rules use the same issuer, form and publication cutoff.

## Replay the study

The Financial Document Retrieval Engine (FDRE) recorded the prior document
ID for each comparison in its [September 2026 snapshot][snapshot]. From
the repository root, install the Polars extra and download the two files
once. The replay runs offline and checks the SHA-256 of each decompressed
CSV against FDRE's recorded digest before reading the rows.

```sh
python -m pip install '.[polars]'
data=$(mktemp -d)
repo=https://raw.githubusercontent.com/kenchengkc/the-financial-document-retrieval-engine
commit=6904fd7751f1cc1724fac78a2a2a3c14107598e3
for file in hu5_filings_20260907.csv.gz hu5_risk_changes_20260907.csv.gz
do
  curl -fsSL "$repo/$commit/src/fdre/research/$file" -o "$data/$file"
done
python -m examples.filing_pairs "$data"
```

An existing checkout of that FDRE revision also works. Pass its
`src/fdre/research` directory as the argument.

## What the check establishes

The index contains 5,701 filings from 250 issuers. The script checks the
exact document ID for every labeled pair, including **3,559 annual**
and **1,130 quarterly** comparisons. Unlabeled filings remain candidates.

Following [FDRE's selection rule][rule], the period must end strictly
before the current period and the filing must be public by the current
filing's `available_at` time. Period dates use midnight UTC. For a 10-Q,
`History.nearest` targets 365 days before the current period end. For a
10-K, targeting the last eligible second gives the latest earlier period.

A separate check holds the target and period cutoff fixed and moves
the knowledge cutoff across each prior's release. The prior must be
absent one second before release and win at release. For Apple, the
March 2025 filing first qualifies at 10:00:46 UTC on May 2, 2025.

Agreement measures how well the join reproduces the recorded rule.
That rule has no distance limit. Of the 1,130 quarterly priors, 829
fall between six days before the target and one day after it. The
other **301 end 78 to 281 days after the target**. The replay checks that
[`FrameIndex.join_nearest`](../../docs/joins.md#match-a-target-inside-a-historical-snapshot)
with a seven-day tolerance leaves those 301 probes unmatched and keeps
the exact prior for each of the other 829. The tolerance is a sensitivity
check. It cannot establish fiscal comparability. This snapshot contains
no amendments and has one filing per issuer, form and period.

[snapshot]: https://github.com/kenchengkc/the-financial-document-retrieval-engine/blob/6904fd7751f1cc1724fac78a2a2a3c14107598e3/src/fdre/research/hu5_filing_snapshot.py
[rule]: https://github.com/kenchengkc/the-financial-document-retrieval-engine/blob/6904fd7751f1cc1724fac78a2a2a3c14107598e3/src/fdre/research/filing_diffs.py#L79-L147
