# Keeping the search index in RAM

A request can spend more time waiting for vector pages than scoring
candidates. This showed up even on the Jaccard path, which never computes
candidate density. We measured search p95 of 11.67 ms on that path in one
Quora run under memory pressure. The entire retrieval budget was 10 ms.

Two changes address different reads in the [live example](live.py).

* **Reuse the vectors in Faiss.** The reranker used to read 50 scattered
  rows of `corpus.npy` after every search. It now calls `reconstruct_batch`
  with the IDs returned by the same search. Both index types store the
  original float32 vectors. An IVF direct map costs about 4 MiB on Quora.
  On CQADupStack reconstruction happens before local IDs receive the
  forum offset. The scoring formula and stable ordering are unchanged.
  A compressed index would need a separate equivalence check.
* **Keep the search buffers resident.** Pass `--lock-index` to
  `python -m examples.quora.live` for both serving orders. At warmup the
  [search worker](resident.py) calls POSIX `mlock` on the flat vectors or
  the IVF centroids, list vectors, IDs and any direct map. Budget roughly
  780 MiB for Quora or 670 MiB for all twelve forums, plus page alignment
  and the rest of the application. Run the trials sequentially. Each
  worker releases its locks on exit, including after a warmup failure.

Locking is optional. Check the worker's locked-memory allowance and
available RAM before enabling it. On Linux, `ulimit -l` commonly reports
the per-process limit in KiB. A failed lock aborts the run. Omit the
flag to allow paging. Locking the index leaves less memory for the
encoder, the trace server and other applications. It cannot bound
latency under arbitrary load.

In [three rounds on the merged MLflow server](https://github.com/kenchengkc/mlflow-trace-archive-bench/blob/main/results/retrieval/coverage.md#keeping-retrieval-under-10-ms)
both rankers stayed below 10 ms at retrieval p95 in both serving orders.
Every ordered candidate list and top ten matched the original run for
that ranker. Explicit SDK flushes between groups of 200 requests are
outside the retrieval span.

## Compare the same 50 candidates

Use the [prepared data and client environment](README.md#reproduce).
The POSIX [lookup probe](lookup.py) alternates which lookup runs first,
compares every vector and score, and fails on the first disagreement.
It times lookup and density only, using the saved query vectors to
isolate that work. The live benchmark embeds every question anew.

```sh
python -m examples.quora.lookup "$d" "$d/test.jsonl" "$d/corpus.npy"
python -m examples.quora.lookup "$stack" "$stack/test.jsonl" "$stack/corpus.npy" \
  --stack-cache "$cache"
```

We used a fresh APFS clone as the reference file (`cp -c` on macOS),
then ran again with that same file. Separate copies let us observe file
faults even when building a flat index had just read the original.
A new file does not guarantee a cold cache. Check `major_faults` in
the output. No machine-wide cache flush is needed.

| Dataset | Pass | File faults | File p95 (ms) | Faiss p95 (ms) |
| --- | --- | ---: | ---: | ---: |
| Quora | First | 48,937 | 2.053 | 0.027 |
| Quora | Repeat | 0 | 0.044 | 0.027 |
| CQADupStack | First | 42,838 | 1.164 | 0.027 |
| CQADupStack | Repeat | 0 | 0.044 | 0.028 |

The Faiss lookup recorded zero major faults on all four passes. All
1,157,250 candidate vectors per pass across the two datasets and their
density scores matched. This checks the matrix and index used here,
including the order of tied candidates.

## Isolate a cold index

The live search uses ordinary in-memory Faiss indexes. To test the cost
of missing pages separately, we opened a new file-backed Quora IVF
index for each arm with Faiss CPU 1.16.1 on Apple Silicon. We measured
the first 200 searches at 128 probes, then repeated the same queries.
Both unlocked and locked indexes returned identical IDs and scores.

| Lock at load | Lock time (ms) | Major faults on first pass | Search p95 after 25 warmups (ms) | Repeat p95 after 25 warmups (ms) |
| --- | ---: | ---: | ---: | ---: |
| No | — | 49,329 | 24.689 | 0.972 |
| Yes | 263.341 | 0 | 0.967 | 0.974 |
| Yes | 262.768 | 0 | 0.976 | 0.982 |
| No | — | 49,329 | 24.698 | 0.980 |

Use a new copy for each trial. This macOS example measures the 175
searches after warmup and counts major faults across all 200. The
[measurements](residency.json) include the first 25 as well. These
are search-only timings. They demonstrate the effect of residency.
The earlier live run had no per-query page counters, so its exact
breakdown between paging and other contention is unknown.

```sh
work=$(mktemp -d)
for trial in off1 on1 on2 off2; do
  cp -c "$d/ivf.faiss" "$work/$trial.faiss"
  python - "$work/$trial.faiss" "$d/test.jsonl" "$trial" <<'PY'
import json, resource, sys, time
from itertools import islice
import faiss
from examples.quora.develop import percentiles
from examples.quora.resident import lock_buffers
from examples.quora.search import search

faiss.omp_set_num_threads(1)
with open(sys.argv[2]) as stream:
    vectors = [json.loads(line)["vector"] for line in islice(stream, 200)]
index = faiss.read_index(sys.argv[1], faiss.IO_FLAG_MMAP_IFC | faiss.IO_FLAG_READ_ONLY)
index.nprobe = 128
if sys.argv[3].startswith("on"):
    start = time.perf_counter_ns()
    lock_buffers(index)
    print("lock_ns", time.perf_counter_ns() - start)
for _ in range(2):
    faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
    times = []
    for vector in vectors:
        start = time.perf_counter_ns()
        search(index, vector)
        times.append(time.perf_counter_ns() - start)
    print("faults", resource.getrusage(resource.RUSAGE_SELF).ru_majflt - faults)
    print("search_ns", percentiles(times[25:]))
PY
done
```
