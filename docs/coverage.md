# Can missing calls change the winner?

In a [200-question Quora trial](https://github.com/kenchengkc/mlflow-trace-archive-bench/blob/main/results/retrieval/coverage.md),
both retrievers answered every question. Only 87 questions had complete traces
for both runs in PostgreSQL. On those 87, the new ranker **lost** by 0.00153
nDCG@10. The MLflow SDK could read all 200 pairs. On that set, the new
ranker **won** by 0.00366. Both comparisons came from the same requests.

Use `revision-coverage` to see what incomplete logs can tell you. It needs
the original list of requests, including the ones absent from both logs.
Never build that list by joining the two exports.

## Try it with three questions

Install with `python -m pip install .` in the repository root.
The challenger returned an empty list on the second question. Remove that
line to simulate a lost call.

```sh
d=examples/retrieval
out=$(mktemp -d)
sed '2d' "$d/challenger.jsonl" > "$out/partial.jsonl"
revision-coverage "$d/documents.jsonl" "$d/queries.jsonl" -k 2 \
  --baseline "$d/served.jsonl" --challenger "$out/partial.jsonl" \
  --missing-jsonl "$out/gaps.jsonl"
cat "$out/gaps.jsonl"
```

The two complete pairs favor the challenger by **0.3155**. The full
three-query change could be anywhere from **−0.1230 to +0.2103**.
The output gives `"winner": "unknown"` and identifies the missing response.

```json
{"id": "q2", "cutoff": "5", "missing": ["challenger"]}
```

The baseline put the relevant document first on `q2`, scoring 1. Without
the challenger response, the change on this question is between −1 and 0.
Use the original `"$d/challenger.jsonl"` and omit `--missing-jsonl` to see
what happened. The empty list scores zero and the baseline wins by 0.1230.

## Check an MLflow export

Use the same [documents, query instances and cutoffs](retrieval.md#input-contract)
you used for evaluation. Give each request a unique ID, even when the text
repeats. Export the successful traces for each run as JSONL. Keep the
retriever's logged query ID, cutoff and ordered document revisions.

```sh
revision-coverage docs.ri queries.jsonl --archive --verify -k 10 \
  --baseline baseline.jsonl --challenger challenger.jsonl \
  --retriever retrieve --missing-jsonl missing.jsonl
```

Add `--candidate-span search` if every supplied trace should include the
candidate pool. An entire call can be absent, even an entire run. A supplied
trace must still contain the requested spans. Duplicate and unexpected
queries, failed traces, wrong cutoffs, and revisions outside their visibility
window are errors. A gap report is written only after validation succeeds,
to a new path. Cutoffs are decimal strings to preserve 64-bit timestamps.

## Read the limits

- **Coverage.** `observed` counts calls on each side and their intersection.
  `judged_queries` counts requests with at least one visible relevant document.
  Unjudged requests still count toward latency.
- **Quality.** `ndcg_delta.observed` is the mean challenger score minus
  baseline score on paired, judged requests. For the lower bound, give each
  missing challenger a zero and each missing baseline a one. For the upper
  bound, reverse those assignments. Keep every known score in both sums.
  Divide by all judged requests, including those missing both calls.
  The winner is certain only if the entire interval favors one side or
  collapses to a tie. With no paired judgments the observed change is null.
  With no judgments the bounds are also null.
- **Latency.** `challenger_p95_ns` uses every observed challenger retrieval
  duration, including those without baseline calls. For 100 planned requests,
  put all missing durations first and then last in sorted order. The 95th
  duration in each ordering bounds p95. Five missing durations still leave
  a finite upper bound. Six make the upper bound unknown (`null`).
  Plain `id` and `hits` logs have no clocks.

These are worst-case limits for this fixed roster. They make no assumption
about which requests disappeared. They do not measure sampling uncertainty
on future traffic. To check a 10 ms budget, compare the upper bound with
10,000,000 ns. An observed p95 below budget alone is insufficient.

Exit 0 means the diagnostic ran successfully, including when the winner
is unknown. Exit 2 indicates an input error. Use the gap file to look up
original records, verify the recovered responses, and run
[`revision-compare`](compare.md) for the full rollout check.
