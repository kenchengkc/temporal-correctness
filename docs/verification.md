# Verification

Run `make check` after [setting up a checkout](../CONTRIBUTING.md#set-up-a-checkout).
The tests compare source identities even when values repeat or are null.
The extended runs below cover specific inputs. They cannot validate an
upstream feed or prove correctness for every input.

## Historical joins

[Replay a correction with Polars](reference.md#check-polars-grouping-keys)
to test entity keys, or [enumerate release schedules](bounds.md#independent-checks)
when the timestamp itself is uncertain. Both comparisons check the
identity of each winning source.

## Historical vector search

The original search and randomized archive results use
[b17f285](https://github.com/kenchengkc/temporal-correctness/commit/b17f2850fd0ea2d1b0e59dd1f006d2e44afc825c).
[CI](https://github.com/kenchengkc/temporal-correctness/actions/runs/52225748510)
runs smaller cases on each push.

The [Rust suite](../tests/retrieval.rs) compares row positions and scores
with independently rebuilt snapshots. It tries all 16,807 assignments of
five revision slots at five cutoffs and four values of k. Other tests cover
numeric limits, simultaneous changes, concurrent readers and larger
shuffled histories.

The [Python oracle](../tests/integration/test_vectors.py) rounds inputs to
binary32, sums products in order and sorts all winners. It passed 100,000
generated histories with nine query/time pairs each. The count excludes
7,004 discarded draws and repeated checks of the same history in reverse
order, one query at a time and in batches.

Install the `test` extra. The run used Linux x86-64, Python 3.12.16,
NumPy 2.5.5 and Hypothesis 6.179.0.

```sh
cargo test --locked --release --test retrieval
VECTOR_CASES=100000 python -m pytest -q tests/integration/test_vectors.py \
  --hypothesis-seed 20261228 --hypothesis-show-statistics
```

[Trace tests](../tests/integration/test_replay.py) check diagnostics, exit
codes, output handling, 64-bit revisions and HTML escaping. The
[offline test](../tests/integration/test_report_snapshot.py) checks saved
rankings against the questions and counts, then reads them back from the
rendered report.

The full [MiniLM experiment](../examples/sklearn_history/README.md) and
[Faiss replay](../examples/sklearn_history/FAISS.md) run outside CI because
they require external files. NumPy and Rust agreed on 210 historical and
210 final rankings, including exact scores. Two environments on the same
machine produced identical embedding files and HTML. Rebuilding the delayed
trace also reproduced the saved report byte for byte.

## Published and searchable rankings

The [Rust test](../tests/retrieval.rs) enumerates 59,049 histories at
five cutoffs and four values of k, including zero. It sorts each full
snapshot before filtering for readiness. Both rankings matched in all
1,180,980 comparisons.

The [Python test](../tests/integration/test_searchable.py) checks both
engines against a direct scan. It compares identities, scores, readiness
times, candidate ranks and outcomes. Both engines matched over 100,000
histories with 11 probes each. A separate case crosses an archive block
boundary with 4,609 live windows and gaps in the input positions.

```sh
SEARCHABLE_SEED=100000 SEARCHABLE_CASES=100000 python -m pytest -q tests/integration/test_searchable.py
```

On [VersionQA](../examples/versionqa.md), a NumPy scan reconstructed 52
dated snapshots and checked every score in both top fives. We rebuilt
the HNSW index at five search depths with two readiness schedules.
Two runs on the same CPU produced identical traces, reports and counts
for all ten configurations.

## Indexing delays

The [repair test](../tests/integration/test_backfill_oracle.py) rebuilds
each snapshot from the raw documents for every subset of repairs, even
irrelevant and superseded revisions. Across 262,144 histories it tried
49,962,592 subsets, each on nine queries. Every prefix matched the best
overlap for its budget. The test also checked both initial rankings,
gains and tie order.

```sh
BACKFILL_SEED=262144 BACKFILL_CASES=262144 python -m pytest -qs tests/integration/test_backfill_oracle.py
python -m checks.backfill --periods 131072 --limit 96
python -m checks.backfill --periods 524288 --limit 96
```

The [streaming check](../checks/backfill.py) feeds the CLI queries and
a recorded run in reverse order. Of the four published targets, one is
pending, one misses the candidate pool, one drops out and one reaches
the user. The fifth document moves into the searchable top four and
also reaches the user. The script checks both sets of counts and every
repair entry under a 96 MiB Linux address-space limit.

| Queries | Repairs checked | Peak CLI RSS |
| ---: | ---: | ---: |
| 1,048,576 | 131,072 | 46.7 MiB |
| 4,194,304 | 524,288 | 48.0 MiB |

These runs use one-dimensional vectors. RSS excludes filesystem cache
and temporary storage. Allow several GiB of free disk space.

## Archive verification

The [randomized test](../tests/integration/test_disk_oracle.py) built,
closed and reopened 100,000 archives. Each received 11 probes.
A Python scan rounded coordinates to
binary32 and checked counts, order, source rows and scores. Cases include
signed tick and unsigned revision limits, NUL bytes in IDs, combining
characters, ties, unknown availability and deletions.

For [sparse batches](../benchmarks/disk.md#sparse-cutoffs), a second check
builds all 136 closed intervals on 16 ticks. It compares the SQL rows with
a direct scan for each of the 65,535 nonempty cutoff sets. CI uses seven ticks.

```sh
DISK_SEED=2026122800 DISK_CASES=100000 python -m pytest -q tests/integration/test_disk_oracle.py
FULL_WINDOWS=1 python -m pytest -q tests/integration/test_disk_oracle.py -k every_window
```

- [Parquet](../tests/integration/test_parquet_stream.py) covers nullable
  vectors and mixed batch boundaries.
- [CLI tests](../tests/integration/test_archive_cli.py) cover late failures,
  damaged archives and output publication.
- [Time buckets](../tests/integration/test_buckets.py) cover interleaved
  buckets that spill to disk, signed bounds and undefined recall.
- End-to-end runs cover a [large archive](../benchmarks/disk.md) and
  [a million queries](../benchmarks/trace.md).

### Exhaustive archive model

The [enumerator](../checks/exhaustive_disk.py) tries every assignment of
eight possible states to the revision slots. A slot is absent, has unknown
availability, or is live or deleted at tick −1, 0 or 1. Each ID encodes
one history. Input rows interleave IDs and revisions. Unsigned revision
numbers span SQLite's signed integer limit.

Each reopened archive receives 12 probes at five cutoffs with k large
enough to return every live ID. A Python scan selects the highest released
revision per ID, drops winning deletions, then scores and sorts the rest.
It compares every position, ID, revision, availability tick, score and
visible count. Small dyadic fractions keep all products and sums exact.
The randomized tests cover a wider range of coordinates.

| Measurement | [Nine slots](../tests/fixtures/disk-exhaustive.jsonl) | [Eight slots](../tests/fixtures/disk-staged.jsonl) |
| --- | ---: | ---: |
| Histories | 134,217,728 | 16,777,216 |
| Input revision rows | 1,056,964,608 | 117,440,512 |
| IDs per archive | 2,048 | 16,384 |
| Independent archive builds | 65,536 | 1,024 |
| Ranked lists checked | 786,432 | 12,288 |
| ID–probe comparisons | 1,610,612,736 | 201,326,592 |
| Returned hits checked | 722,686,464 | 89,656,320 |

The models overlap. Each column counts one run. The field
`id_cutoff_pairs` counts each probe, including different vectors at the
same cutoff. There are 671,088,640 distinct (ID, cutoff) pairs for nine
slots and 83,886,080 for eight.

The nine-slot run used direct insertion. Both
[the first archive implementation](https://github.com/kenchengkc/temporal-correctness/commit/e899d939ef1bd62cba33446f4b4c14851ba514e4)
and [the optimized implementation](https://github.com/kenchengkc/temporal-correctness/commit/783eb1808d95dbdf46dbac5824b761fb9b9dab4a)
produced identical input and result digests for every shard. The
eight-slot run used larger groups on the optimized builder. Every archive
had at least 69,632 rows, above the 65,536-row cutoff for staging and
sorting window metadata before insertion.

#### Check the counts independently

Let m count the release ticks at or before the cutoff. Each slot has
8 − 2m states with no released candidate. With s slots, (8 − 2m)ˢ
histories have no winner. In the rest, flipping the winning revision
between live and deleted pairs each live history with a deleted one.
That gives (8ˢ − (8 − 2m)ˢ) / 2 hits per probe across all IDs. Each slot
has seven nonempty states, so the input contains 7s × 8ˢ⁻¹ rows.

The [CI test](../tests/integration/test_disk_evidence.py) fixes each
shard's high octal digits and counts all completions of the six low slots.
It checks shard continuity and group and probe counts without rebuilding
the archives. Verifying the digests requires a full replay.

#### Rerun selected shards or both models

Use a release wheel built from the checkout. Each line of output covers a
half-open range of 1,048,576 histories. Copy its `slots`, `group`, `start`
and `end` to replay that shard. This checks the first nine-slot shard.

```sh
mkdir -p target/benchmarks
python -m checks.exhaustive_disk --slots 9 --group 2048 \
  --start 0 --end 1048576 > target/benchmarks/first.json
head -n 1 tests/fixtures/disk-exhaustive.jsonl | cmp - target/benchmarks/first.json
```

Both runs take several CPU hours. Use Bash from the repository root.
If running shards in parallel, concatenate results in order of `start`.

```bash
set -eu
out=$(mktemp -d)
for spec in '9 2048 disk-exhaustive' '8 16384 disk-staged'; do
  read -r slots size name <<< "$spec"
  for ((i=0; i<8**slots; i+=1048576)); do
    python -m checks.exhaustive_disk --slots "$slots" --group "$size" \
      --start "$i" --end "$((i + 1048576))"
  done > "$out/$name.jsonl"
  cmp "$out/$name.jsonl" "tests/fixtures/$name.jsonl"
done
```

### Reading archives across Python versions

A single release wheel from
[5397ed0](https://github.com/kenchengkc/temporal-correctness/commit/5397ed06ece1f1510ff709270e4187520005e257)
ran on four CPython versions on Linux x86-64. Each built a 1,048,576-row
archive, verified all four files and answered 64 probes twice per file.
[All 16 combinations](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/portability.jsonl)
agreed on the input fingerprint, three snapshot counts and an independent
NumPy ranking digest covering the exact binary64 scores of 630 hits.

| Runtime index in the results | CPython | SQLite | NumPy |
| ---: | --- | --- | --- |
| 0 | 3.11.18 | 3.55.0 | 2.0.2 |
| 1 | 3.12.16 | 3.55.0 | 2.5.5 |
| 2 | 3.13.5 | 3.46.1 | 2.5.5 |
| 3 | 3.14.11 | 3.55.0 | 2.5.5 |

Before installing NumPy, each environment also built the MiniLM archive
from 872 rows. All 16 writer/reader pairs reproduced the same 210 JSON
Lines records for the historical Faiss trace. These results apply only
to the Linux builds above.

To [compare environments](../checks/portability.py), install the same
project build and NumPy in each. Run from the repository root with paths
to the Python executables. The default check uses 256 rows. Allow several
GiB of free space and more time for the larger run.

```sh
python -m checks.portability /path/to/first/python /path/to/second/python
mkdir -p target/benchmarks
python -m checks.portability --shape archive --directory .. \
  /path/to/first/python /path/to/second/python > target/benchmarks/portability.jsonl
```

## Nearest matches and rolling features

[Revision 08eb0c6](https://github.com/kenchengkc/temporal-correctness/commit/08eb0c6c162797ffd0cbabe2b2920348479d50e4)
adds [nearest-event joins](joins.md#match-a-target-inside-a-historical-snapshot)
and [window aggregates](windows.md). The checks use three sources of
expected answers.

- **Dated records.** The [SEC replay](../examples/filing_pairs) checks
  the exact prior filing, the second it became available and the second
  before. A seven-day tolerance rejects 301 quarterly comparisons.
  The [payroll replay](../examples/payroll) checks 1,075,680 sums
  against differences of levels taken directly from the workbook.
- **Independent SQL.** The [generated tests](../tests/integration/test_oracles.py)
  use DuckDB to select the highest eligible revision of each event
  before removing tombstones. The [nearest query](../checks/nearest_oracle.sql)
  checks source positions, including the first identical copy. The
  [window query](../checks/window_oracle.sql) checks both counts and
  the nullable sum. These queries are separate from the faster
  [benchmark query](../benchmarks/aggregate.py).
- **Direct scans.** The [enumerator](../examples/exhaustive.rs) checks
  whether any eligible row supersedes a candidate. The reference scan uses
  only the raw rows. For each history the enumerator checks 25 two-clock and
  five single-clock lookups, all 125 combinations of target and cutoffs,
  and the 15 closed intervals at five knowledge cutoffs. A separate
  [prefix test](../tests/index.rs) checks every live subset for trees
  of one through twelve leaves.

### Results on December 29, 2026

The [CI matrix](https://github.com/kenchengkc/temporal-correctness/actions/runs/52469681135)
passed on both Python versions and the minimum and stable Rust toolchains.
The longer checks ran separately against the same source.

Each SQL test accepted 5,000 generated histories and discarded 876 draws.
The nearest join agreed with SQL on **1,250,000 probes**. Each was
checked without a distance limit and with limits of zero and one tick.
The rolling operator agreed on **1,260,000 windows**. Both one and five
partitions returned the same rows in the same order. These counts exclude
the repeated settings.

The Rust checks covered every assignment of eight states to each
event/revision slot. A slot is absent, has unknown availability, or
is live or deleted at one of three release times. Both runs agreed
with the direct scan on every comparison.

| Events × revisions | Histories | Backward lookups | Nearest matches | Rolling windows |
| --- | ---: | ---: | ---: | ---: |
| 3 × 3 | 134,217,728 | 4,026,531,840 | 16,777,216,000 | 10,066,329,600 |
| 5 × 2 | 1,073,741,824 | 32,212,254,720 | 134,217,728,000 | 80,530,636,800 |

Three revision slots allow a deletion followed by a restoration. Five
events exercise tied times and fallback across an uneven tree. The models
overlap and use one entity, fixed IDs, timestamps and payloads. The counts
apply to these finite inputs. They exclude development runs and retries.

We checked the 32 and 256 completed case ranges for gaps and overlaps
and verified the number of comparisons in each. Each range used the same
release executable. A completed range contains 4,194,304 histories.

### Reproduce the comparisons

Use a release build with the test dependencies. The extended runs use
Linux x86-64, Rust 1.101.0, Python 3.14.11, Hypothesis 6.179.0,
Polars 2.2.0 and DuckDB 2.0.1.

```sh
NEAREST_CASES=5000 WINDOW_CASES=5000 POLARS_MAX_THREADS=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q tests/integration/test_oracles.py -k 'nearest or windows' \
  --hypothesis-seed 20261229 --hypothesis-show-statistics

cargo build --locked --release --example exhaustive
target/release/examples/exhaustive 3 3
target/release/examples/exhaustive 5 2
```

The two full runs can take hours. To split both into independent ranges
on Linux, replace the last two commands with the following. Each line of
output identifies a half-open case range and its comparison counts.
Rerun individual ranges by passing their start and end as the last two
arguments.

```sh
set -e
for model in "3 3 32" "5 2 256"
do
  set -- $model
  seq 0 "$(($3 - 1))" | xargs -P 3 -n 1 sh -ec '
    first=$((4194304 * $3))
    target/release/examples/exhaustive "$1" "$2" "$first" "$((first + 4194304))"
  ' sh "$1" "$2"
done
```

## Feature joins on December 27, 2026

[Revision f5b0b32](https://github.com/kenchengkc/temporal-correctness/commit/f5b0b32c808ad3fba65bcf3d0856e8e407aca713)
passed [CI](https://github.com/kenchengkc/temporal-correctness/actions/runs/52040994780).
The larger checks below ran separately on Linux x86-64 at the same revision.

| Events × revisions | Half-open case range | Histories | Lookup comparisons | Mismatches |
| --- | --- | ---: | ---: | ---: |
| 3 × 3 | [0, 134217728) | 134,217,728 | 4,026,531,840 | 0 |
| 5 × 2 | [0, 536870912) | 536,870,912 | 16,106,127,360 | 0 |
| 5 × 2 | [536870912, 1073741824) | 536,870,912 | 16,106,127,360 | 0 |

The [Rust enumerator](../examples/exhaustive.rs) checked 30 answers per
synthetic history. Three revision slots allow deletion and restoration.
Five events test ties and fallback across subtrees in an uneven tree.

DuckDB agreed on **15,200,000** SQL probes across 20 seeds with 10,000
valid examples each. The count excludes repeated scalar and batch calls,
discarded draws, fixed cases and reruns. These small cases use the scalar
fallback. Rust batch tests and [million-probe runs](../benchmarks/joins.md)
exercise regrouping.

To reproduce, use Rust 1.101.0, CPython 3.12.16, pytest 9.2.0,
Hypothesis 6.179.0, Polars 2.2.0 and DuckDB 2.0.1. Install the `test`
extra and run from the repository root in Bash.

```bash
set -e
cargo build --locked --release --example exhaustive
target/release/examples/exhaustive 3 3
target/release/examples/exhaustive 5 2 0 536870912
target/release/examples/exhaustive 5 2 536870912 1073741824
for seed in {2026122701..2026122720}; do
  REVISION_CASES=10000 python -m pytest tests/integration/test_oracles.py -q \
    --hypothesis-seed "$seed" --hypothesis-show-statistics
done
```

## Independent checks

- The [Python scan](../python/temporal_correctness/__init__.py)
  validates all rows, picks each event's highest visible revision and
  returns the latest live event. Both native indexes agree on shared cutoffs.
- [DuckDB SQL](../checks/oracle.sql) ranks eligible rows in two windows.
  Tests compare source positions at independent cutoffs on
  [generated histories](../tests/integration/test_oracles.py), then reverse,
  duplicate and shift the input. Separate tests check invalid inputs.
- [Native tests](../tests/index.rs) check structural sharing, extreme ticks,
  deletion and restoration, concurrent ownership, large batch scattering,
  absent entities and boundary lengths.
- [Frame tests](../tests/integration/test_adapter.py) check nanosecond
  precision, cleared matches, mutable input buffers and agreement with
  Polars. [CLI tests](../tests/integration/test_audit.py) cover clean and
  leaky tables and invalid output paths.
- The offline [GDP replay](../examples/vintages/README.md) checks the
  original release order, every permutation and both sides of a simultaneous
  two-quarter update. An optional extractor refreshes the sample from
  primary sources.

## Exhaust a finite model

```sh
cargo run --locked --release --example exhaustive -- 3 2
cargo run --locked --release --example exhaustive -- 3 3
```

[The enumerator](../examples/exhaustive.rs) tries eight states for each
event/revision slot. Each slot is absent, has unknown availability, or is
live or deleted at one of three ticks. Fixed event times and IDs include
ties and out-of-order IDs. Any higher eligible revision defeats a row,
even if it deletes the event. History checks all 25 pairs of bounds from
−2 through 2. Timeline checks all five shared cutoffs.

The 3 × 3 run covers 8⁹ = 134,217,728 histories and 4,026,531,840 lookups.
Coverage of input orders, IDs, timestamp values and payloads is limited.
Other tests vary them independently.
To split a run, pass a half-open case range as the last two arguments.
`cargo run --release --example exhaustive -- 3 3 42 43` replays only case 42.

## Extend the generated test

```sh
REVISION_CASES=10000 python -m pytest tests/integration/test_oracles.py -q \
  --hypothesis-seed 2026122701 --hypothesis-show-statistics
```

Each valid history gets 76 SQL probes plus single-clock and metamorphic
checks. The default is 75 examples. Vary the seed for longer runs and save
any failing example. Hypothesis can repeat histories across runs.

## Rebuild distributions

```sh
python -m pip install 'maturin>=1.10,<2'
maturin build --locked --release --sdist --out dist
```

Inspect the wheel in a fresh virtual environment outside the checkout.
It includes the typed reference package and native extension. The root
module lets you run the reference without Rust. After Rust edits, run
`maturin develop --release` in a virtual environment with the test dependencies.
