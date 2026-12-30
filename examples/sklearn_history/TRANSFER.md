# Can yesterday’s queries prioritize today’s embedding queue?

Suppose a new release changes dozens of API pages and we can embed only
15 of them before serving traffic. Does the last release tell us where to
start?

On six scikit-learn release transitions, using the previous top five for the
same 30 questions recovered **825.87 of 900** exact hits in expectation.
Uniform selection recovered **751.83**. That 8.23 percentage point advantage
fell to **0.75 points** when we excluded all past questions about each test
question’s target module. At five repairs the module holdout trailed uniform
selection. Track recurring and unfamiliar workloads separately when
evaluating a queue policy.

## Results

The first table pools 900 slots across six releases. The second shows
150 slots per release with **15 repairs per batch**. The tie range gives
the worst and best attainable totals under arbitrary tie breaks within
each plan. It measures only the effect of breaking ties.

| Repairs | Uniform | Recurring | Question out | Module out | Hindsight |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 710.00 | 710.00 | 710.00 | 710.00 | 710.00 |
| 5 | 723.94 | 763.48 | 728.70 | 721.24 | 781.00 |
| 10 | 737.89 | 800.11 | 751.67 | 738.60 | 825.00 |
| 15 | 751.83 | 825.87 | 771.91 | 758.61 | 851.00 |
| Tie range at 15 | 710–851 | 818–841 | 752–833 | 738–819 | 851–851 |

| Release | Pending | Uniform | Recurring | Question out | Module out | Hindsight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.2.2 | 78 | 128.19 | 138.37 | 131.80 | 129.25 | 146.00 |
| 1.3.2 | 98 | 106.81 | 123.00 | 110.37 | 108.48 | 126.00 |
| 1.4.2 | 92 | 119.87 | 132.75 | 119.16 | 117.17 | 138.00 |
| 1.5.2 | 49 | 132.65 | 143.20 | 134.81 | 130.79 | 148.00 |
| 1.6.1 | 46 | 139.22 | 147.55 | 144.39 | 142.86 | 150.00 |
| 1.7.2 | 52 | 125.10 | 141.00 | 131.38 | 130.06 | 143.00 |

## What each plan knows

For each adjacent pair of [releases](sources.json), delay all new and edited
vectors in the second release. Apply removals and suppress superseded versions
immediately. Each simulation starts with the previous snapshot fully indexed.
Rank the entire [pending batch](queues.json) by the number of previous exact
top-five lists containing each stable API ID. A new ID starts at zero.

- **Uniform** samples the entire batch without replacement.
- **Recurring** uses all 30 previous rankings.
- **Question out** removes the test question from the previous rankings.
- **Module out** removes every question whose designated target shares the
  test target’s import module, such as `sklearn.metrics`. This hides questions.
  Other queries can still retrieve documents from that module.
- **Hindsight** uses the current rankings to maximize overlap for one shared
  queue. It is a diagnostic ceiling for that shared plan.

Both holdouts rebuild the plan for each fold and score only the excluded
questions. Every question contributes once per release. The 13 modules
contain one to eight [questions](questions.json) each, so excluding a module
also changes how much history is available. The panel repeats across releases.
These are descriptive results for one workload and one encoder.

Does the drop come from having less history? A [matched control](SIZE_CONTROL.md)
removed the test question and enough random questions to leave the same
history size as the module holdout. At 15 repairs, that control recovered
769.31 hits versus 758.61 for the module holdout. Which questions were
missing mattered even after matching the number of prior rankings.

## Why the counts are exact

Use the [saved MiniLM reference](report.json.gz) at the publication cutoff.
A hit must match **both ID and revision**. Under a fixed exact ranking, removing
other candidates cannot displace a ready top-five hit. Restoring a missing
vector therefore recovers precisely its number of appearances in the current
top five. If a tie spans `n` vectors and only `r` fit, each has inclusion
probability `r/n`. The script uses rational arithmetic until display.

The metric measures preservation of reference results. Answer quality,
approximate search errors, latency and variable costs remain unmeasured.
Only the [original 1.7.2 experiment](FAISS.md#what-to-fix-first) rebuilt
Faiss after each repair. Here all six delays are simulated, and priorities
use earlier rankings even for 1.7.2.

## Related work

The [Big ANN streaming benchmark](https://proceedings.neurips.cc/paper_files/paper/2025/file/63092d79154adebd7305dfd498cbff70-Paper-Datasets_and_Benchmarks_Track.pdf)
scores recall against insertions minus deletions at query time. Here we
also track publication time, so a missing vector can count against the
published reference even when a search over the indexed subset is exact.

[Optimal Freshness Crawl Under Politeness Constraints](https://www.microsoft.com/en-us/research/wp-content/uploads/2019/05/SIGIR__Optimal_Freshness_Crawl_Under_Politeness_Constraints.pdf)
allocates a finite crawl budget using page importance and change rates.
In this experiment we already know which pages changed. We test whether
previous rankings predict their importance for a single batch of repairs.
We assume every embedding costs one unit.

## Reproduce

From the repository root with Python 3.11+, the first command uses the
standard library and checked-in data. The second independently reconstructs
all 415 queue entries from seven checksum-pinned source archives, downloading
about 50 MB on first use. Both print the same tables.

```sh
python -m examples.sklearn_history.transfer
python -m examples.sklearn_history.transfer --verify-sources .replay-cache
```

Run `python -m pytest -q tests/integration/test_transfer.py` with pytest
installed. A small independent index checks every budget by enumerating
subsets and re-ranking the remaining documents. To regenerate the underlying
embeddings and rankings, follow [the full study](README.md#reproduce-the-experiment).
