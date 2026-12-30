# Catch a release regression at 99% recall

A synthetic rollout with a million queries passes two separate 99%
recall checks. Comparing the queries directly reveals **10,000 lost
targets** and 10,000 gains. On the first release the challenger falls
from 100% to 96%. On the next it improves from 96% to 100%. The other
two releases stay perfect. Every result is a live revision.

[Run the check on your logs](../docs/compare.md) or
[inspect a real Faiss example](https://kenchengkc.github.io/temporal-correctness/rollout.html).

## How much work does pairing save?

Each row covers two orders of execution on the same machine. One
invocation times the comparison first and the other times the two
independent replays first. RSS is the highest resident memory of the
paired command across those orders. The paired report includes the
first 100 priority examples. All queries count toward every decision.

| Queries | Input | Two replays | Paired check | Paired peak RSS | HTML |
| ---: | --- | ---: | ---: | ---: | ---: |
| 100,000 | Plain | 36.89–36.91 s | 13.43–13.47 s | 39.3 MiB | 68 KB |
| 100,000 | MLflow | 41.65–42.14 s | 16.96–17.08 s | 39.3 MiB | 91 KB |
| 1,000,000 | Plain | 373.14–378.88 s | 137.45–137.73 s | 38.9 MiB | 68 KB |
| 1,000,000 | MLflow | 407.13–414.10 s | 169.67–177.17 s | 38.2 MiB | 91 KB |

[Raw results](rollout.jsonl) from the [benchmark implementation](https://github.com/kenchengkc/temporal-correctness/tree/318df2a7e1c4b076fa8b7b97262d8909bf0829de)
include each timing, exit code, process peak
RSS, all four release summaries and both input sizes. At one million
queries, the two plain logs total 118 MB and the two MLflow-style logs
total 1.734 GB. SQLite temporary files need extra disk space. The memory
figures exclude those files, input generation and the OS file cache.

The commands answer different questions. Each `revision-replay` loads
the roster and also scores the latest corpus to detect hindsight.
`revision-compare` shares the cutoff rankings, skips that latest search
and computes paired losses and release gates. This measures the two
complete workflows. It cannot isolate speedup from any one optimization.

## Check the result without a model

The [generator](rollout.py) uses 384 distinct unit basis vectors and
four releases of 384 documents. Each release rotates the assignment by
one. For a query on coordinate j at release t, the unique correct ID is
(j − t) mod 384, revision t. This gives an independent expected answer
without invoking the index. In each group of 100 queries, change one
result at release 1 in the baseline and one at release 0 in the
challenger to the next live ID. Write both runs in reverse query order.
Use one synthetic retrieval span per trace for the MLflow format.

The benchmark checks exact totals for both runs, the comparison,
its failures and each release. Every timed child must exit as expected.
The paired command exits 1. Zero tolerated overall loss passes, while
the target loss, query regression and per-release checks all fail.
The benchmark itself exits 0 when the assertions hold.

## Reproduce

Use a [release build](../CONTRIBUTING.md) on macOS or Linux. Start with
1,000 queries. The larger loop takes time and uses several GB of scratch
space. Set `--directory` to choose another volume.

```sh
maturin develop --release --locked
python -m benchmarks.rollout --queries 1000 --mlflow --html-limit 100
for n in 100000 1000000; do
  for format in '' '--mlflow'; do
    for order in '' '--compare-first'; do
      python -m benchmarks.rollout --queries "$n" --html-limit 100 $format $order
    done
  done
done
```

These measurements predate the failed-snapshot shortcuts in the viewer.
Each CLI runs in a fresh process. Wall time includes interpreter startup,
parsing, indexing, exact ranking, checking the hits and writing outputs.
It excludes fixture generation and independent assertions. Measurements
used an Apple M5 running macOS, CPython 3.11.5, SQLite 3.42.0 and batches
of 128. Other benchmark work shared the machine. Two orders show run
variation, with no claim about latency on other hardware. The corpus
is fixed, k is one and the vectors repeat. Use the
[archive benchmark](disk.md) to study growth in document count.
