# Audit a Faiss retrieval run

A flat vector index can rank its entire collection exhaustively and still
return documents from the future. Test this by changing only the collection
available to [Faiss](https://github.com/facebookresearch/faiss).

Start with [the scikit-learn replay](README.md) and its generated
`sklearn-run` directory. From the repository root, run the following with
`uv` installed. Faiss runs in an isolated environment. The two output
files must be new.

```sh
data=sklearn-run
for mode in final historical; do
  uv run --isolated --no-project --python 3.12 --with faiss-cpu==1.16.1 --with numpy==2.5.5 \
    python -m examples.sklearn_history.faiss_run "$data" --mode "$mode" \
    --out "$data/$mode.jsonl"
done
```

[The adapter](faiss_run.py) uses the same normalized vectors for both runs.
It maps every returned integer label back to the exact document ID and
revision inserted into that index. The trace contains one JSON object per
query, including an empty `hits` list if no documents are live.

First audit the final snapshot. Expect **exit 1** because some hits refer
to unavailable versions.

```sh
revision-replay "$data/documents.jsonl" "$data/queries.jsonl" \
  --run "$data/final.jsonl" --min-recall 1
```

Then audit the historical run. The adapter groups queries by cutoff, picks
the highest released revision of each ID, drops deletions and builds one
`IndexFlatIP` per group. This rebuild is practical for seven distinct cutoffs.
Expect **exit 0** for this run.

```sh
revision-replay "$data/documents.jsonl" "$data/queries.jsonl" \
  --run "$data/historical.jsonl" --min-recall 1
```

## Results on the 210-query panel

| Faiss collection | Invalid hits | Exact historical top-five overlap | Eligible target found | Exit |
| --- | ---: | ---: | ---: | ---: |
| Final snapshot | 458 / 1,050 | 581 / 1,050 | 101 / 157 | 1 |
| Rebuilt at each cutoff | 0 / 1,050 | 1,050 / 1,050 | 146 / 157 | 0 |

All 458 invalid versions were from the future. For example,
`freeze-model@1.1.3` returned the 1.6.1 version of
`sklearn.pipeline.Pipeline` in first place with the final index.
The historical run ranked the same symbol first with its 1.1.3 revision.
A check on document IDs alone would miss this discrepancy.

The recall threshold checks the fraction of exact historical hits recovered
across all queries. It compares sets of ID and revision pairs within each
query, ignoring rank. Finding a designated target is a separate measure
limited to queries whose target exists at that cutoff.

These counts were measured on Linux x86-64 with Python 3.12.16 and the
pinned packages above. Faiss uses binary32 vectors and can accumulate
scores differently from the Rust reference, which widens both operands to
binary64 before multiplying. Near ties can change rank or membership at
the top-five boundary. Faiss can also select different IDs on exact ties.
A recall shortfall with zero invalid hits warrants checking the scores and
tie policy before attributing it to the snapshot.

## A delayed embedding batch

The final snapshot has another failure mode. Suppose deletion and revision
metadata are up to date, but the newest batch of embeddings has yet to
arrive. A stale version should already be hidden. Its replacement cannot
be retrieved until the embedding job finishes.

We simulated this failure by withholding live vectors first released in
1.7.2 **after** resolving the highest released revision of each ID.
Faiss could still fill every top-five list with valid evidence.
This is a controlled intervention on the scikit-learn panel.

| Panel | Valid hits | Exact top-five hits recovered | Recall |
| --- | ---: | ---: | ---: |
| First six releases | 900 / 900 | 900 / 900 | 100.0% |
| 1.7.2 | 150 / 150 | 115 / 150 | 76.7% |
| Overall | 1,050 / 1,050 | 1,015 / 1,050 | 96.7% |

For `rolling-validation@1.7.2`, the developer asks how to expand a
training window and test on later observations. The reference ranks
`TimeSeriesSplit` first. The delayed index puts `LeavePOut` first and
omits `TimeSeriesSplit` entirely. Across the last release, the number of
questions that find a designated target falls from 25 to 21.

[Inspect the trace](delayed.jsonl) or [read the seven time summaries](periods.jsonl).
To reproduce, use the same `sklearn-run` directory as above.

```sh
data=sklearn-run
uv run --isolated --no-project --python 3.12 --with faiss-cpu==1.16.1 --with numpy==2.5.5 \
  python -m examples.sklearn_history.faiss_run "$data" --mode delayed \
  --out "$data/delayed.jsonl"
revision-archive build "$data/documents.jsonl" "$data/docs.ri" --dimension 384
revision-replay "$data/docs.ri" "$data/queries.jsonl" --archive --verify -k 5 \
  --run "$data/delayed.jsonl" --min-recall 0.95
```

The overall gate passes with exit 0. Add a gate at the same threshold
for each cutoff and the command exits 1. It still writes the diagnostic
file. The threshold is illustrative.

```sh
revision-replay "$data/docs.ri" "$data/queries.jsonl" --archive -k 5 \
  --run "$data/delayed.jsonl" --min-recall 0.95 \
  --by-time "$data/periods.jsonl" --min-bucket-recall 0.95
```

The archive fingerprint on the published CPU run was
`7f6cf627ecfca193e06e6b434f0215c5cf8b5ce0589dfe12a93b9c54f1a7056e`.
Re-encoding the input on different hardware can change individual vector
bits. The offline regression test checks that each delayed ranking starts
with the surviving hits of the original reference ranking. The full
experiment reruns the external index, including the extra hits that fill
the remaining slots.
