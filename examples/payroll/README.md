# When did payroll growth change sign?

US nonfarm payrolls **grew by 133,000** in the three months through
August 2007 according to the September 2007 vintage. By February 2009 the
same months showed a **loss of 39,000**. By February 2012 the estimate
was positive again. Comparing only the first and last estimates misses
that reversal.

| Vintage | June change | July change | August change | Three-month gain |
| --- | ---: | ---: | ---: | ---: |
| September 2007 | +69 | +68 | −4 | +133 |
| February 2009 | +54 | −65 | −28 | −39 |
| February 2012 | +75 | −40 | −18 | +17 |
| February 2026 | +78 | −26 | −31 | +21 |

All values are seasonally adjusted, in thousands of employees. To check a
row in the [Philadelphia Fed's EMPLOY workbook](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/employ),
subtract the May 2007 level from August 2007 in one column. For example,
`EMPLOY09M2` gives 137,552 − 137,591 = −39.

## Reproduce the audit

Run from the repository root with Python 3.11+ and Rust 1.89+. The workbook
stays outside the checkout. Once downloaded, the replay works offline.

```sh
python -m pip install '.[polars]' fastexcel
curl -fLsS -o /tmp/employMvMd.xlsx \
  https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/employMvMd.xlsx
python -m examples.payroll /tmp/employMvMd.xlsx --html payroll.html
```

Open `payroll.html` in a browser. Choose **Next reversal** or change the
period end, then drag the slider to inspect what a later snapshot reported.
The file contains the checked changes for all 2,880 periods and needs no network
connection.
Omit `--html` for a text summary. The command refuses to overwrite a file.

For each of **720 end months** from January 1965 through December 2024,
compare the next month's vintage with every later vintage through
February 2026. Count each end month once per horizon. A reversal requires
strictly opposite signs. Zero qualifies as neither sign.

| Months of growth | Ever opposite | Opposite in February 2026 | Reversed, then returned to original sign | Reversed, then ended at zero |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 101 | 58 | 42 | 1 |
| 3 | 41 | 30 | 10 | 1 |
| 6 | 32 | 22 | 10 | 0 |
| 12 | 23 | 18 | 5 | 0 |

The [replay](./__main__.py) turns 733 columns into 10,489 revisions.
It computes consecutive monthly differences *within* each vintage and
emits a record when a difference first appears or changes. Revision Index
sums the visible records for each interval. An independent check subtracts
the two endpoint levels directly in the workbook column, bypassing the
revision log. All **1,075,680 windows** matched, including the expected
number of live and non-null months.

## Clocks and source

Both clocks use the last UTC second of the labeled month. A June change
has a June event time and usually first appears in a July vintage. The
vintage month sets the knowledge cutoff. This convention tests monthly
replays only. The [source notes](https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/EMPLOY/specific_documentation_employ.pdf)
describe benchmark revisions and cases where a vintage incorporates
corrections to a press release. A vintage need not reproduce the first
published headline. February 2026 is a fixed comparison date, and later
revisions remain possible.

Data from the Federal Reserve Bank of Philadelphia's
[Real-Time Data Set for Macroeconomists](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-for-macroeconomists).
The script checks the SHA-256 of the selected table as UTF-8 CSV, including
the `DATE` column, rows January 1964 through December 2024 and vintage
columns February 1965 through February 2026. Adding newer rows or columns
does not change the sample. A change inside it stops the replay. The
repository's MIT license covers the code. The workbook remains with its source.
