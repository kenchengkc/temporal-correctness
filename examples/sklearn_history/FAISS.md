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
