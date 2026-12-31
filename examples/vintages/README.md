# Which GDP estimate was available?

On July 15, 2025, the second quarter was over. Its [first US real GDP
estimate](https://www.bea.gov/sites/default/files/2025-07/gdp2q25-adv.pdf)
was still 15 days away. A feature drawn from the seven rows in
[gdp.csv](gdp.csv) should have returned [**Q1, −0.5%**](https://www.bea.gov/sites/default/files/2025-06/gdp1q25-3rd.pdf).
Joining on quarter end alone and taking the last revision in the file
returns **Q2, +3.8%**, published on September 25.

With the Python package installed, run this from the repository root.
It uses the local CSV and needs no network access.

```sh
python -m examples.vintages
```

The [September release](https://www.bea.gov/sites/default/files/2025-09/gdp2q25-3rd.pdf)
updated both quarters at once. To replay what happened, fix the event cutoff
at the end of each quarter and move the knowledge cutoff by one second.

| Event cutoff | September 25 at 12:29:59 UTC | At 12:30:00 UTC |
| --- | ---: | ---: |
| Through Q1 | −0.5% | −0.6% |
| Through Q2 | +3.3% | +3.8% |

A lookup by release time alone cannot distinguish the two questions.
The script checks all four results, including their revision numbers.

## Audit a daily feature

At 16:00 UTC every calendar day from April 1 through September 30, 2025,
set both cutoffs to that instant. The script compares the index with the
reference scan across all 183 decisions and counts mistakes from the
event-only rule above.

| Event-only result | Days |
| --- | ---: |
| Supplied a value before this sample had any releases | 29 |
| Used Q2 while only Q1 was available | 29 |
| Picked a later revision of the right quarter | 119 |
| Matched the visible record | 6 |

These counts depend on this two-quarter extract and the chosen dates.
The first 29 days have no match because the extract starts with Q1.
A longer history could supply an earlier quarter.

## Change the input order

```sh
python -m examples.vintages --all-orders
```

The extra check tries all 5,040 permutations of the seven rows. For each
order, it checks both batch APIs on all 183 daily cutoffs, then checks
`History` on 48 more pairs of cutoffs. These pairs cross the two quarter
ends with the six release times, probing each boundary at the exact second
and one second before. The 2,086,560 lookups are checked against a direct
maximum over eligible rows, valid here because there are no deletions.

## Source and clock conventions

Data from the [U.S. Bureau of Economic Analysis](https://www.bea.gov/help/faq/145).
Each row links to the archived release. Growth is the seasonally adjusted
change from the preceding quarter expressed at an annual rate. The integer
`change_bp` stores hundredths of a percentage point. The event timestamp is
the quarter's last UTC second by convention. We use each embargo cutoff
(8:30 a.m. EDT) as inclusive publication time and assume zero ingestion lag.
A production replay should use the time the pipeline actually received the data.

Revision IDs 1–3 label the advance, second and third estimates. Q1 revision 4
is the annual update in the Q2 third estimate. The sample ends there.
Later publications can revise these figures again.

To audit the fixture against the six originals, install Poppler's
`pdftotext` and run the optional extraction with network access. It reads
the embargo headers and opening paragraphs on page one. The parser is
specific to these six releases.

```sh
python -m examples.vintages.extract | diff -u examples/vintages/gdp.csv -
```

## Audit a generated Parquet table

With the Polars extra installed, the first command creates a new directory
and materializes 183 daily decisions with the event-only bug. The second
returns status 1 and writes row-level evidence of all 177 premature releases.

```sh
python -m examples.vintages.claims gdp-demo
revision-audit gdp-demo/revisions.parquet gdp-demo/claims.parquet --unit s --out gdp-demo/audit.parquet
```

The interactive [replay](https://kenchengkc.github.io/temporal-correctness/gdp.html) embeds actual index answers
at each publication boundary. [Its source](../../docs/replay.html) is one HTML
file that makes no network requests until you follow a link. Regenerate it with
`python -m examples.vintages.snapshot` and check it with the `--check` flag.
If you have Node.js, Playwright and its Chromium browser installed, run
`node examples/vintages/check_replay.cjs` to test the controls at three widths.
