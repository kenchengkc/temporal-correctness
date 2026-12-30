# Audit a Faiss run

We asked 30 questions at each of seven scikit-learn releases. A hit counts
when its ID **and revision** match a member of the exact top five for that
query. An eligible target is an API the question names that existed then.

| Collection searched by Faiss | Invalid hits | Exact hits recovered | Eligible target found |
| --- | ---: | ---: | ---: |
| Latest release for every question | 458 | 581 / 1,050 | 101 / 157 |
| Rebuild at each cutoff | 0 | 1,050 / 1,050 | 146 / 157 |
| Delay the final embedding batch | 0 | 1,015 / 1,050 | 142 / 157 |

All 458 invalid hits came from the future. For example, the first run
answered `freeze-model@1.1.3` with the 1.6.1 revision of
`sklearn.pipeline.Pipeline`. The second returned the same ID at 1.1.3.

## A delayed embedding batch

For 1.7.2, we applied edits and deletions immediately but withheld 52
new or changed vectors. The [recorded trace](delayed.jsonl) filled
every list with valid versions. It recovered 115 of 150 exact hits on
that release, down from 150. Nineteen questions lost at least one hit.

Look up `rolling-validation` in the [report](https://kenchengkc.github.io/temporal-correctness/faiss.html). The expected first hit,
`TimeSeriesSplit`, was waiting for its vector. Faiss returned `LeavePOut`
first. Across the release the number of questions finding their target
fell from 25 to 21.

```sh
python -m examples.sklearn_history.report --release 1.7.2 > study.html
```

## What to fix first

We built an eight-list [Faiss IVF index](https://github.com/facebookresearch/faiss/wiki/FAQ#analyzing-accuracy-issues-with-indexivfpq)
over the 416 ready vectors. Probing more lists fixed the search misses.
All 35 pending hits remained out of reach.

| Lists probed | Pending | Published hits / 150 | Searchable hits / 150 |
| ---: | ---: | ---: | ---: |
| 1 | 35 | 84 | 114 |
| 2 | 35 | 103 | 137 |
| 4 | 35 | 114 | 148 |
| 8 | 35 | 115 | 150 |

With four probes, Faiss missed one ready member of the published top
five and one alternative that moved up when a vector was pending.

Next we ranked the delayed vectors by [recoverable hits](../../docs/diagnosis.md).
We rebuilt `IndexFlatIP` after each addition. All 22 useful additions
matched the predicted counts. The other 30 vectors never appeared in
these questions' exact top five.

| Vectors restored | Same 30 questions | Leave one out | Random selection, expected |
| ---: | ---: | ---: | ---: |
| 0 | 115 | 115 | 115.00 |
| 5 | 130 | 119 | 118.37 |
| 10 | 138 | 133 | 121.73 |
| 15 | 143 | 134 | 125.10 |

Each column counts hits out of 150. For **leave one out**, we built a
new plan from 29 questions, scored only the unseen question and repeated
for all 30. Uniform selection without replacement gives
`115 + 35 × budget / 52` expected hits. The 95% threshold takes 15
repairs on the original panel. That budget reaches 89.3% on held-out
questions. The ranking is specific to the workload.

The rankings above use the current release. In a separate
[queue experiment](TRANSFER.md), we used only the preceding release’s
rankings to prioritize a new batch, then scored the plan on the next release.

## Reproduce

Build `sklearn-run` with the [CPU setup](README.md#reproduce-the-experiment).
Use fresh output paths. The first script prints both tables and writes the
inputs for a single-release audit.

```sh
python -m pip install faiss-cpu==1.16.1
d=sklearn-run
python -m examples.sklearn_history.backfill "$d" "$d/repair"
revision-replay "$d/documents.jsonl" "$d/repair/queries.jsonl" \
  --readiness "$d/repair/ready.jsonl" --run "$d/repair/run.jsonl" \
  --backfill "$d/plan.jsonl"
```

For all seven snapshots, record one trace per collection. Expect exit 1
for `final` and exit 0 for `historical`. The `delayed` trace clears 95%
overall but fails the [per-release gate](../../docs/retrieval.md#diagnose-a-single-bad-release).

```sh
for mode in historical delayed final; do
  python -m examples.sklearn_history.faiss_run "$d" --mode "$mode" \
    --out "$d/$mode.jsonl"
done
revision-replay "$d/documents.jsonl" "$d/queries.jsonl" \
  --run "$d/historical.jsonl" --min-recall 1
revision-replay "$d/documents.jsonl" "$d/queries.jsonl" \
  --run "$d/delayed.jsonl" --min-recall 0.95 \
  --readiness "$d/repair/ready.jsonl" --min-searchable-recall 1 \
  --by-time "$d/periods.jsonl" --min-bucket-recall 0.95
```

Compare [the seven summaries](periods.jsonl). Faiss can accumulate
binary32 scores differently from the binary64 reference or choose
different IDs at tied scores. Check those boundaries before drawing
conclusions about a retriever.
