# Does the missing history explain the module holdout?

The [transfer study](TRANSFER.md) scored a queue policy on questions
excluded from its history. Withholding an entire API module removed up to
eight questions. Would removing the same number at random hurt as much?

Across six simulated release transitions, excluding the test question alone
recovered **771.91** of 900 exact top-five hits in expectation. Removing
additional random questions to match each module’s size lowered that to
**769.31**. Removing the actual module lowered it to **758.61**.
The matched gap was **10.70 hits, or 1.19 percentage points**, with the
same direction on all six transitions.

## Matching history size

For each test question, let `k` be the number of questions targeting its
API module. Always exclude that question. For the control, choose `k−1`
other questions uniformly without replacement from the remaining 29.
Questions from the same module are eligible. Both plans have `30−k`
previous-release rankings. Rank the delayed batch by prior top-five
frequency and repair 15 vectors, averaging uniformly over ties. Only
the test question earns credit in each comparison.

| Module size | Test questions | Retained rankings | Possible histories per question |
| ---: | ---: | ---: | ---: |
| 1 | 7 | 29 | 1 |
| 2 | 8 | 28 | 29 |
| 7 | 7 | 23 | 475,020 |
| 8 | 8 | 22 | 1,560,780 |

The control averages within each question before summing the 30 questions.
The table gives expected hits out of 150 per release. Differences and totals
use unrounded values.

| Release | Question out | Matched size | Module out | Matched minus module |
| --- | ---: | ---: | ---: | ---: |
| 1.2.2 | 131.80 | 131.39 | 129.25 | 2.14 |
| 1.3.2 | 110.37 | 109.68 | 108.48 | 1.20 |
| 1.4.2 | 119.16 | 119.28 | 117.17 | 2.11 |
| 1.5.2 | 134.81 | 134.14 | 130.79 | 3.35 |
| 1.6.1 | 144.39 | 143.53 | 142.86 | 0.67 |
| 1.7.2 | 131.38 | 131.29 | 130.06 | 1.23 |
| Total | 771.91 | 769.31 | 758.61 | 10.70 |

On this panel, which questions were removed mattered even at equal
history sizes. The gap is consistent with related questions sharing useful
priorities. It does not identify the reason for that overlap. The encoder,
question panel and adjacent snapshots are shared, so these six observations
cannot establish how large the effect would be on new traffic.

## Exact calculation

All **15,811,619** question–history pairs per transition contribute. There
is no Monte Carlo error. These combinations reuse the same questions and
provide no extra independent observations.

The [script](size_control.py) assigns one bit to every subset of `k` removed
questions. A question’s mask selects the `C(29, k−1)` subsets that omit it.
For each pending API, bit counts track how often it appeared in retained
rankings. If `a` candidates outrank it and `t` share its priority including
itself, its chance of repair is `(15−a)/t` clipped to the interval from
zero to one. The calculation uses exact fractions. The largest mask spans
5,852,925 subsets. This approach is practical for the frozen 30-question
panel and grows combinatorially with panel size.

## Reproduce

From the repository root, run the study offline with Python 3.11+.
The second command needs pytest. Its six-question example independently
enumerates every deletion and repair subset for each feasible budget.

```sh
python -m examples.sklearn_history.size_control
python -m pytest -q tests/integration/test_size_control.py
```
