# Would a better average justify switching indexes?

[Inspect all 210 comparisons](https://kenchengkc.github.io/temporal-correctness/rollout.html)
or [try the three-query CI example](../../docs/compare.md).

## Two extra matches can hide a lost answer

We rebuilt two Faiss indexes at each of seven scikit-learn releases.
Both searched the same live, ready vectors, including the simulated
[delay on 1.7.2](FAISS.md#a-delayed-embedding-batch). The baseline split
the vectors into eight lists and searched four (IVF). The challenger
searched a graph (HNSW, M=16, efSearch=10). Both use inner product.

| Top-five reference | IVF | HNSW | Gained | Lost | Queries worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published | 981 / 1,050 | 983 / 1,050 | 31 | 29 | 21 |
| Searchable | 1,015 / 1,050 | 1,013 / 1,050 | 32 | 34 | 24 |
| Queries with a labeled hit | 140 / 157 | 139 / 157 | 2 | 3 | 3 |

On 1.1.3 published matches fell from 145 to 140 and on 1.7.2 from 114
to 111. All three losses of a labeled hit were the same question about
local anomalies on 1.1.3, 1.5.2 and 1.6.1. IVF returned
`sklearn.neighbors.LocalOutlierFactor` first. HNSW omitted it.
These are repeated observations of one question. A team relying on that API
could keep it as a regression test and try deeper graph search.

### Reproduce the comparison

Follow the [CPU setup](README.md#reproduce-the-experiment) and
[backfill example](FAISS.md#reproduce) to create `sklearn-run` and
`sklearn-run/repair/ready.jsonl`. Use Faiss CPU 1.16.1 and new paths.
The recorder runs on one thread and trains IVF only on the vectors
searchable at that cutoff.

```sh
d=sklearn-run
ready="$d/repair/ready.jsonl"
python -m examples.sklearn_history.faiss_run "$d" --mode historical \
  --readiness "$ready" --nprobe 4 --out "$d/ivf4.jsonl"
python -m examples.sklearn_history.faiss_run "$d" --mode historical \
  --readiness "$ready" --links 16 --ef-search 10 --out "$d/hnsw10.jsonl"
revision-compare "$d/documents.jsonl" "$d/queries.jsonl" \
  --readiness "$ready" --baseline "$d/ivf4.jsonl" --challenger "$d/hnsw10.jsonl" \
  --max-recall-drop 0 --max-searchable-drop 0 --max-target-losses 0 \
  --by-snapshot "$d/releases.jsonl" --max-snapshot-drop 0 \
  --html "$d/rollout.html" --jsonl "$d/changes.jsonl"
```

The command exits 1. Only the overall published gate passes. Faiss versions,
architectures and ties can change the last few hits. The
[saved comparison](rollout.json.gz) is the embedded JSON from the same
command run on the [archived MLflow pair](https://github.com/kenchengkc/mlflow-trace-archive-bench/blob/main/results/retrieval/export.md#reproduce-the-archive-study)
with `--retriever retrieve`. The archive study creates synthetic trace IDs
and 1 ms span durations. The per-release counts matched the plain logs
byte for byte. [Tests](../../tests/integration/test_pages.py) check each
change against the saved exact rankings independently.

## A smaller graph and a wider search

We varied graph connectivity (M) and the search frontier (efSearch).
Each cell shows **published / searchable** match counts. Exact rankings
use five hits per query, with one empty searchable snapshot on VersionQA.
The total possible counts are 1,050 / 1,050 and 485 / 480 respectively.

| M | efSearch | scikit-learn | VersionQA |
| ---: | ---: | ---: | ---: |
| 8 | 5 | 906 / 934 | 118 / 303 |
| 8 | 10 | 975 / 1,005 | 157 / 380 |
| 8 | 20 | 1,009 / 1,044 | 177 / 427 |
| 16 | 5 | 943 / 972 | 148 / 354 |
| 16 | 10 | 983 / 1,013 | 166 / 410 |
| 16 | 20 | 1,006 / 1,038 | 182 / 446 |

Switching from **16/5 to 8/10** improved both totals on both datasets.
It still lost the first labeled hit on `likelihood-ratios@1.2.2` and
`local-anomalies@1.7.2`. On [VersionQA](../versionqa.md), 19 questions
lost searchable matches. Ten had no corresponding drop in published
overlap. For `versionqa-124` on 2011-11-15, all five published targets
were pending. Published overlap stayed at zero while searchable overlap
fell from four to zero.

The smaller graph reduced total serialized bytes from 5,278,494 to
5,081,990 across seven scikit-learn builds, and from 277,184,482 to
266,740,554 across 51 nonempty VersionQA builds. These sums include
stored vectors. They measure the cost of saving all the snapshots.
Serving memory, latency and answer quality need separate measurements.

Use the above `d` and `ready` values, or [prepare VersionQA](../versionqa.md#reproduce)
and set `d=versionqa-run` and `ready="$d/ready.jsonl"`.
Each index uses efConstruction=80. Expect the zero-regression check to fail.

```sh
for m in 8 16; do
  for ef in 5 10 20; do
    stem="$d/graph-$m-$ef"
    python -m examples.sklearn_history.faiss_run "$d" --mode historical \
      --readiness "$ready" --links "$m" --ef-search "$ef" \
      --index-sizes --out "$stem.jsonl" > "$stem-sizes.json"
  done
done
revision-compare "$d/documents.jsonl" "$d/queries.jsonl" --readiness "$ready" \
  --baseline "$d/graph-16-5.jsonl" --challenger "$d/graph-8-10.jsonl" \
  --max-recall-drop 0 --max-searchable-drop 0 --max-searchable-regressions 0 \
  --html "$d/graphs.html" --jsonl "$d/graphs.jsonl"
```
