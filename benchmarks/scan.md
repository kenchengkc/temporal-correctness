# Measuring the Rust scanner

The streaming path has to score documents visible to many queries without
changing the exact result of a single dot product. We first changed the
matrix layout and then revisited the cost of validating input blocks.
These timings measure the Rust scanner in isolation. Use the
[disk benchmark](disk.md) for end-to-end costs including SQLite and Python.

## Two rankings in one pass

The [readiness benchmark](../examples/scan_bench.rs) compares a single
scan with two scans, one over published windows and one over windows
clipped to vector readiness. The baseline gets the clipped windows
before timing starts. Both methods return counts and ordered top tens.
The benchmark checks every row and score after timing.

Each batch below has 64 historical probes, 8,192 windows and 384
coordinates. Every eighth vector stays pending. The rest become ready
after 0 to 499 ticks. Times are medians on a shared Xeon Platinum 8573C
with Rust 1.101.0. They exclude file access and Python.

| Revisions per ID | One pass | Two scans | One pass faster |
| ---: | ---: | ---: | ---: |
| 1 | 47.21 ms | 68.87 ms | 16/18 |
| 4 | 22.31 ms | 41.41 ms | 17/18 |
| 64 | 4.83 ms | 7.52 ms | 18/18 |

Each invocation warms both methods and measures them in both orders.
Group the CSV rows by workload, revision count and query count.

```sh
cargo build --release --locked --example scan_bench
for i in {1..9}; do
  taskset -c 6 target/release/examples/scan_bench --readiness > "scan-$i.csv"
done
```

## Layout

A scalar loop streamed through the coordinates for each active query.
The alternative sorts queries by cutoff and packs the same coordinate
from eight queries into one contiguous row. This gives the compiler
independent additions to run in parallel. Every dot product uses the
original coordinate order. If a visibility window includes only part of
a tile, we compute just the active lanes.

The table shows selected median elapsed milliseconds from seven alternating
pairs. Each input has 8,192 windows and 384 coordinates. A paired batch of
128 probes uses 64 distinct vectors at historical and final cutoffs.
Wins count pairs where the tiled run completed sooner. The
[raw CSV](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/scan.csv) includes every width and both binaries.

| Revisions per ID | Workload | Probes | Visible pairs | Scalar ms | Tiled ms | Tiled wins |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | History | 64 | 260,563 | 129.585 | 25.771 | 7 / 7 |
| 4 | History | 1 | 2,048 | 2.866 | 3.502 | 4 / 7 |
| 4 | History | 64 | 114,827 | 44.924 | 17.976 | 6 / 7 |
| 4 | Paired | 128 | 245,899 | 92.223 | 26.330 | 7 / 7 |
| 64 | History | 7 | 896 | 2.165 | 2.771 | 1 / 7 |
| 64 | Paired | 128 | 16,322 | 8.878 | 5.681 | 6 / 7 |

The gains depend on how many queries share a live document. A single
query has no other lanes to share its work with. Deep histories and
narrow batches can also leave most lanes empty.

## Validation

We ran a second experiment with the tiled layout held fixed. Both
versions validate all supplied windows, even those invisible to the
batch. For each valid vector the original validator searched for the
first non-finite value. The revised version reduces a finiteness flag
across all coordinates and only searches for the bad position when the
flag is false. This allows vectorization even when one or zero probes
see a window. An invalid vector can cost a second pass.

| Revisions per ID | Workload | Probes | Original ms | Reduction ms | Reduction wins |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | History | 1 | 3.630 | 2.388 | 6 / 9 |
| 4 | History | 1 | 2.946 | 2.768 | 6 / 9 |
| 64 | History | 1 | 1.971 | 0.918 | 7 / 9 |
| 64 | History | 7 | 2.574 | 1.945 | 8 / 9 |
| 4 | Paired | 128 | 30.235 | 24.078 | 6 / 9 |
| 64 | Paired | 256 | 8.175 | 16.346 | 2 / 9 |

[All nine pairs](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/validation.csv) were taken on a shared VM during
concurrent verification jobs. Wall times vary considerably between
pairs. The clearest improvements are in narrow scans. The last row
shows a regression in this sample. Treat both experiments as local
measurements, with no assurance of a speedup on another processor or
workload. The medians come from separate experiments and should not be
chained into an overall speedup.

## Reproduce

The [benchmark program](../examples/scan_bench.rs) builds a deterministic
in-memory data set, uses the interval tree as a reference and checks every
visible count, ordered hit and score bit pattern after timing. Timed work
includes scanner construction, pushing the input in roughly 1 MiB blocks
and collecting the top ten. One warmup precedes each sample. Both
builds use Cargo's default release profile on Linux x86-64, rustc 1.101,
AMD EPYC 9V74. Each run was pinned to one logical CPU.

From a full checkout in Bash, copy the same harness to both source trees.
Choose an available CPU on your own machine.

```bash
set -euo pipefail
lab=$(mktemp -d)
build() {
  local name=$1 commit=$2
  mkdir "$lab/$name"
  git archive "$commit" | tar -x -C "$lab/$name"
  cp examples/scan_bench.rs "$lab/$name/examples/"
  (cd "$lab/$name" && cargo build --release --locked --example scan_bench)
}
measure() {
  local first=$1 second=$2 count=$3
  echo 'build,pair,workload,versions_per_id,queries,visible_pairs,elapsed_ns'
  for ((i=1; i<=count; i++)); do
    order=("$first" "$second")
    if ((i % 2 == 0)); then order=("$second" "$first"); fi
    for name in "${order[@]}"; do
      taskset -c 6 "$lab/$name/target/release/examples/scan_bench" |
        awk -v b="$name" -v i="$i" 'NR>1 {print b "," i "," $0}'
    done
  done
}
build scalar d07b6668458b5c848aece3f7d92f552bf036574b
build tiled 4a306fdae012840cf4a843902e258534a9a872ae
measure scalar tiled 7 > "$lab/scan.csv"
build baseline b234d344dbf153cdac868bf2640afc87b3a0a9d8
build reduction 94d885cb410ff891c063b3d10fd130d321b55562
measure baseline reduction 9 > "$lab/validation.csv"
```

Group by workload, depth, probe count and build. Divide the median
`elapsed_ns` by 1,000,000 for each millisecond entry. Use the `pair`
column within a group to count head-to-head wins.
