# Verification

Tests compare source identities, including matches with null or repeated
values. They exercise the contract on a bounded domain. They cannot prove
that an upstream data feed or every possible program input is correct.

## Historical vector search

- The [Rust suite](../tests/retrieval.rs) enumerates 16,807 assignments
  of five revision slots, with five cutoffs and four k values. It compares
  source positions and scores against independent snapshot reconstruction.
  The suite also exercises numeric limits, simultaneous changes, concurrent
  readers and larger shuffled histories.
- A separate [Hypothesis test](../tests/integration/test_vectors.py) passed 100,000
  generated examples at [fcf7e8d](https://github.com/kenchengkc/temporal-correctness/commit/fcf7e8dc969afe0c04750c020fb05291b3979c96)
  with seed 20261227 on Linux x86-64, Python 3.12.16, NumPy 2.5.5
  and Hypothesis 6.179.0. Each uses nine query/time pairs.
  The Python oracle narrows values to binary32, accumulates products in order
  and sorts all winners. Reversals and scalar/batch comparisons are checks
  on the same examples. The count excludes 7,017 discarded draws.
- The [trace tests](../tests/integration/test_replay.py) check diagnosis, exit codes,
  output handling, 64-bit identifiers and HTML data escaping.
  The [offline report test](../tests/integration/test_report_snapshot.py) verifies
  that the saved rankings match the questions and counts and survive a
  round trip through the current viewer.
- For [the MiniLM experiment](../examples/sklearn_history/README.md), the
  NumPy scan checked 210 historical and 210 final-snapshot lists against
  Rust, including exact scores. Two runs in separate environments on the
  same machine produced identical embedding files and HTML. A
  [separate Faiss run](../examples/sklearn_history/FAISS.md) checked the
  trace interface. Those experiments require external artifacts and are
  separate from default CI.

To rerun the extended vector test, install the test extra and run the
following from the checkout.

```sh
cargo test --locked --release --test retrieval
VECTOR_CASES=100000 python -m pytest -q tests/integration/test_vectors.py \
  --hypothesis-seed 20261227 --hypothesis-show-statistics
```

## Archive verification

At [8ac8678](https://github.com/kenchengkc/temporal-correctness/commit/8ac8678d65a6cf2832e508d23baac31237ea4767)
the [randomized archive test](../tests/integration/test_disk_oracle.py) built, closed
and reopened 100,000 databases. Each case probed 11 cutoffs against a
direct Python search. The inputs include signed tick extremes, unsigned
revision extremes, NUL bytes in IDs, combining characters, ties, unknown
availability and deletions. The comparison checks counts, ordering, row
provenance and scores after narrowing each coordinate to binary32.

```sh
DISK_SEED=20261227 DISK_CASES=100000 python -m pytest -q tests/integration/test_disk_oracle.py
```

The [Parquet tests](../tests/integration/test_parquet_stream.py) cover nullable vectors
and mixed batch boundaries. The [archive and trace tests](../tests/integration/test_archive_cli.py)
include late failures, damaged archives and output publication. The
[time bucket checks](../tests/integration/test_buckets.py) cover interleaved buckets
that spill to disk, signed bounds and undefined recall. See the
[large archive](../benchmarks/disk.md) and [million-query replay](../benchmarks/trace.md)
for separate end-to-end tests.

### Exhaustive archive model

The [enumerator](../checks/exhaustive_disk.py) gives each revision slot
eight possible states. A slot is absent, has an unknown release, or is
live or deleted at one of three ticks (−1, 0, 1). It enumerates every
ordered sequence of these states. One document ID encodes one history.
Slots span the signed SQLite integer boundary in unsigned revision space.
The source order interleaves IDs and revisions.

For every archive, close and reopen the file, then run 12 vector probes
at five distinct cutoffs. Ask for enough hits to return the entire live
set. The Python oracle rebuilds the highest known revision per ID for
each cutoff, removes winning deletions, scores and sorts all remaining
rows. It checks every position, ID, revision, availability, score and
visible count. The inputs are small dyadic fractions so all products and
sums are exactly representable. This test focuses on visibility, ordering
and identity. The randomized checks cover a wider range of coordinates.

| Measurement | [Nine slots](../tests/fixtures/disk-exhaustive.jsonl) | [Eight slots](../tests/fixtures/disk-staged.jsonl) |
| --- | ---: | ---: |
| Histories | 134,217,728 | 16,777,216 |
| Input revision rows | 1,056,964,608 | 117,440,512 |
| IDs per archive | 2,048 | 16,384 |
| Independent archive builds | 65,536 | 1,024 |
| Ranked lists checked | 786,432 | 12,288 |
| ID–probe comparisons | 1,610,612,736 | 201,326,592 |
| Returned hits checked | 722,686,464 | 89,656,320 |

Each column counts a bounded model once. The two models share many
cases. The raw field `id_cutoff_pairs` counts probe occurrences, with
several vectors at the same cutoff. There are 671,088,640 distinct
(ID, cutoff) pairs for nine slots and 83,886,080 for eight.

The nine-slot run uses small archives that take the direct insertion
path. We ran this model on both
[the first archive implementation](https://github.com/kenchengkc/temporal-correctness/commit/e899d939ef1bd62cba33446f4b4c14851ba514e4)
and [the optimized implementation](https://github.com/kenchengkc/temporal-correctness/commit/783eb1808d95dbdf46dbac5824b761fb9b9dab4a).
Every shard produced identical input and result digests across the
two runs. The eight-slot run used the optimized implementation with
larger groups. Every archive contained at least 69,632 rows, above
the 65,536-row cutoff for staging and sorting window metadata before
insertion. This exercises the other builder path.

#### Check the counts independently

At a given cutoff, let m be the number of released ticks among the
three possible release times. A slot has 8 − 2m states with no known,
released candidate. For s slots, exactly (8 − 2m)ˢ histories have no
winner. In all remaining histories, swapping the winning state between
live and deleted pairs each live history with a deleted one. The exact
number of returned hits over all IDs for this probe is therefore
(8ˢ − (8 − 2m)ˢ) / 2. Similarly, the number of input rows over all
histories is 7s × 8ˢ⁻¹.

An [offline test](../tests/integration/test_disk_evidence.py) applies this counting
argument within each shard. It fixes the high octal digits, then counts
all completions of the six low slots. It also checks continuity and the
group and probe counts. The test runs in ordinary CI without regenerating
the large archives. It cannot verify a digest without a full replay.

#### Rerun selected shards or both models

Use a release wheel built from the checkout. Each line in a results
file describes a half-open interval of 1,048,576 consecutive histories.
One shard can be reproduced by copying its `slots`, `group`, `start`
and `end` values. The command below checks the first nine-slot shard.

```sh
mkdir -p target/benchmarks
python -m checks.exhaustive_disk --slots 9 --group 2048 \
  --start 0 --end 1048576 > target/benchmarks/first.json
head -n 1 tests/fixtures/disk-exhaustive.jsonl | cmp - target/benchmarks/first.json
```

For both complete runs, use Bash from the repository root. Budget
several CPU hours. Independent shards may run in parallel. Concatenate
their results in increasing order of `start`.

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

One release wheel built at
[5397ed0](https://github.com/kenchengkc/temporal-correctness/commit/5397ed06ece1f1510ff709270e4187520005e257)
ran on four CPython versions on Linux x86-64. Each environment built
its own 1,048,576-row archive. All four environments then opened each
file, ran full verification and answered the same 64 probes twice.
[All 16 combinations](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/portability.jsonl) matched the same
input fingerprint, three snapshot counts and independent NumPy ranking
digest, including the exact binary64 scores of the 630 hits.

| Runtime index in the results | CPython | SQLite | NumPy |
| ---: | --- | --- | --- |
| 0 | 3.11.18 | 3.55.0 | 2.0.2 |
| 1 | 3.12.16 | 3.55.0 | 2.5.5 |
| 2 | 3.13.5 | 3.46.1 | 2.5.5 |
| 3 | 3.14.11 | 3.55.0 | 2.5.5 |

In a separate check before installing NumPy, each environment built
the MiniLM archive from the 872 source rows. All 16 writer and reader
pairs reproduced the same 210 per-query JSON Lines records when
auditing the historical Faiss trace. These checks cover the tested
Linux builds. They do not establish cross-platform compatibility.

To rerun the [archive matrix](../checks/portability.py), install the
same project build and NumPy in the environments you want to compare.
From the repository root, provide paths to the corresponding Python
executables. The default smoke check uses 256 rows. Allow several GiB
of free space and additional time for the larger workload.

```sh
python -m checks.portability /path/to/first/python /path/to/second/python
mkdir -p target/benchmarks
python -m checks.portability --shape archive --directory .. \
  /path/to/first/python /path/to/second/python > target/benchmarks/portability.jsonl
```

## Feature joins on December 27, 2026

[Source revision f5b0b32](https://github.com/kenchengkc/temporal-correctness/commit/f5b0b32c808ad3fba65bcf3d0856e8e407aca713)
passed [the standard CI matrix](https://github.com/kenchengkc/temporal-correctness/actions/runs/52040994780).
The larger checks below ran separately on Linux x86-64 using the same code.
CI keeps the small cases so routine changes are quick to verify.

| Events × revisions | Half-open case range | Histories | Lookup comparisons | Mismatches |
| --- | --- | ---: | ---: | ---: |
| 3 × 3 | [0, 134217728) | 134,217,728 | 4,026,531,840 | 0 |
| 5 × 2 | [0, 536870912) | 536,870,912 | 16,106,127,360 | 0 |
| 5 × 2 | [536870912, 1073741824) | 536,870,912 | 16,106,127,360 | 0 |

The [Rust enumerator](../examples/exhaustive.rs) checked 30 answers per
case. The two shapes cover different failure modes. Three revision slots
allow deletion followed by restoration. Five events exercise an uneven
tree with ties and fallback across subtrees. The counts describe cases in
these fixed synthetic domains.

The separate DuckDB campaign ran 20 seeds with 10,000 valid generated
examples apiece. All **15,200,000** generated SQL probe comparisons
agreed, counting each probe once. This excludes duplicate executions in
the scalar and batch APIs, discarded draws, fixed test cases and reruns.
Small generated cases exercise the scalar fallback. The Rust batch tests
and [million-probe runs](../benchmarks/joins.md) exercise regrouping.

To reproduce the extended run, use Rust 1.101.0, CPython 3.12.16, pytest
9.2.0, Hypothesis 6.179.0, Polars 2.2.0 and DuckDB 2.0.1. From the root
with the test extra installed, run the following in Bash.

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

- The original [Python scan](../python/temporal_correctness/__init__.py)
  validates every row, finds the highest visible revision per event, then
  takes the maximum live event. The two native indexes agree with it on
  shared cutoffs.
- [DuckDB SQL](../checks/oracle.sql) ranks eligible rows in two windows.
  [Generated histories](../tests/integration/test_oracles.py) compare complete source
  positions on independent cutoffs, then reverse, duplicate and shift the
  input. Rejections from validation are tested separately.
- [Native tests](../tests/index.rs) check structural sharing, extreme ticks,
  deletion and restoration, concurrent ownership, large batch scattering,
  absent entities and boundary lengths.
- [Frame tests](../tests/integration/test_adapter.py) check preservation of nanoseconds,
  changes that clear a match, mutation of borrowed input buffers and matching
  output from Polars. [Audit tests](../tests/integration/test_audit.py) launch the CLI,
  including clean, leaky and invalid-output cases.
- The [GDP replay](../examples/vintages/README.md) runs without network access.
  It checks the original release order, every permutation and both sides of
  a simultaneous two-quarter update. The optional extractor can refresh the
  fixture from primary sources.

## Exhaust a finite model

```sh
cargo run --locked --release --example exhaustive -- 3 2
cargo run --locked --release --example exhaustive -- 3 3
```

[The enumerator](../examples/exhaustive.rs) assigns eight possible states
to each event/revision slot. A slot is absent, unknown, or live or deleted
at one of three release ticks. Event times and IDs are fixed, deliberately
including ties and out-of-order IDs. The specification rejects a row
whenever an eligible higher revision exists, even a deletion. It tests all
25 pairs of time bounds in −2 through 2 for History and all five shared
cutoffs for Timeline.

The 3 × 3 run covers 8⁹ = 134,217,728 histories and 4,026,531,840 lookups.
It does not enumerate all input orders, IDs, timestamp values, or payloads.
Other tests vary those independently. To replay case 42 only, use
`cargo run --release --example exhaustive -- 3 3 42 43`. The last two
arguments bound a half-open interval, allowing larger runs to be sharded.

## Extend the generated test

```sh
REVISION_CASES=10000 python -m pytest tests/integration/test_oracles.py -q \
  --hypothesis-seed 2026122701 --hypothesis-show-statistics
```

A valid generated history runs 76 SQL probes plus single-clock and
metamorphic checks. Hypothesis can repeat a history across runs. The
default is 75 examples to keep the local loop short. For a longer run
vary the seed and retain the failing example if a comparison fails.

## Rebuild distributions

```sh
python -m pip install 'maturin>=1.10,<2'
maturin build --locked --release --sdist --out dist
```

Use a fresh virtual environment outside the checkout to inspect the wheel.
The wheel contains both the typed reference package and the native extension.
The root-level Python module keeps the reference usable without installing
Rust. For local development, install the test dependencies and run
`maturin develop --release` in an active virtual environment after Rust edits.
