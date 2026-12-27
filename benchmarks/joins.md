# What does it cost to replay a correction?

The benchmarks separate building an immutable index from looking up another
batch of decisions. They measure elapsed time on synthetic data. There are
two different experiments here. Only the first isolates a change to the
Rust lookup algorithm.

## Locality within one hot entity

```sh
cargo run --locked --release --example locality
```

[The Rust experiment](../examples/locality.rs) constructs a single history
with 262,144 event IDs and four revisions per event. Every seventh event ends
in a deletion. Knowledge times span the history. The event cutoff lags the
knowledge time by 0–255 ticks. Scalar and batch calls return the same million
source positions in the input order. The program compares the entire vectors
after each pair of measurements.

| Order of those same probes | Scalar loop | Batch API |
| --- | ---: | ---: |
| Shuffled | 1,976.1 ms | 343.0 ms |
| Chronological | 284.7 ms | 285.2 ms |

[Measured medians](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/locality.csv) include output allocation, exclude building
the index and generating probes, and use seven timed pairs after one warm-up.
The order of the two methods alternates. Grouping by entity and sorting by
knowledge time inside each group makes nearby probes visit shared nodes.
That cost paid off on shuffled data. There was no meaningful gain on
chronological data. No hardware cache counters were collected.

## End-to-end batch lookups from Python

Run from a clean virtual environment in the repository root with Rust installed.

```sh
python -m pip install '.[bench]'
python -m benchmarks.compare smoke --repeats 1
mkdir -p target/benchmarks
python -m benchmarks.compare small wide hot --repeats 7 > target/benchmarks/run.jsonl
```

[Raw results](https://github.com/kenchengkc/temporal-correctness/blob/fc2773da53807576685d823663dff9adf132b0e6/benchmarks/results.jsonl) include the software versions, seed, all seven
samples, output digest and structure counts. Python 3.12.16, Rust 1.101.0,
Linux x86-64, AMD EPYC 9V74 virtual CPU. Each method ran in a fresh process
with one Polars thread, one DuckDB thread and one OpenBLAS thread. This was
a shared virtual machine with concurrent correctness tests. Results are
specific to the workload and machine. Compare methods on your own data.

The large cases have 1,048,576 unsorted revisions and 1,000,000 unsorted
probes. **Wide** uses 2,048 entities and 128 events per entity. **Hot** uses
one entity with 262,144 events. Both use four revisions per event.

| Data | Clocks | Method | Setup (ms) | Warm median (ms) | Peak process (MiB) |
| --- | ---: | --- | ---: | ---: | ---: |
| Wide | 1 | History | 1,807 | 384 | 711 |
| Wide | 1 | Timeline | 1,649 | 310 | 669 |
| Wide | 1 | Timeline → Polars | 2,008 | 128 | 669 |
| Wide | 2 | History | 1,557 | 388 | 719 |
| Hot | 1 | History | 1,792 | 373 | 753 |
| Hot | 1 | Timeline | 1,553 | 356 | 663 |
| Hot | 1 | Timeline → Polars | 1,811 | 139 | 663 |
| Hot | 2 | History | 1,831 | 382 | 761 |

When the two clocks coincide, compiling change points once and replaying
them with Polars was fastest for repeated large batches. That path cannot
answer independent event and knowledge cutoffs. The two-clock index stores
more state. For Hot it retained 10,679,122 internal nodes across 593,406
roots. Each internal node has two 32-bit child references.

**Small** uses 256 entities, 32 events per entity, two revisions per event,
and 16,384 decisions. For two clocks it measured 15.6 ms setup and 3.9 ms
warm for History and 36.8 ms setup and 144.7 ms warm for the independent
[DuckDB specification](../checks/oracle.sql). The SQL is a clear correctness
baseline. It expands eligible pairs and ranks them twice. It is expensive on
long histories and was run only on Small and Smoke. No comparison with a
tuned temporal database or a general claim about DuckDB follows from this test.

## Measurement boundaries

- The [driver](compare.py) generates deterministic inputs before timing. Events
  are ten ticks apart. Availability adds twice the revision number plus uniform
  integer noise from −2 through 11. Every 37th logical input has unknown
  availability. Each revision independently has a 12% chance of deletion.
- Setup is one cold measurement. For the index paths it includes validation,
  converting Polars columns to Python lists, constructing native vectors,
  retaining an independent Polars snapshot, and, where applicable, compiling
  change points. SQL setup includes opening a connection and registering
  Arrow inputs. It does not validate input histories.
- Each method warms up once. The timed path returns nullable positions in
  probe order and includes conversions, any necessary sort and order
  restoration. Payload gathering, file I/O and checksum work are excluded.
  RSS is the high-water mark of the whole worker, including input generation,
  imports and temporary copies. It is available on Linux and macOS.
- An independent NumPy oracle inverts the synthetic permutation and searches
  revisions in descending order, moving to older events for unresolved probes.
  Every method must return the same digest of all positions, including nulls,
  for a given shape and clock mode. A failed comparison aborts the run.
