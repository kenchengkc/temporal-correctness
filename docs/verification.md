# Verification

Tests compare source identities, including matches with null or repeated
values. They exercise the contract on a bounded domain. They cannot prove
that an upstream data feed or every possible program input is correct.

## Independent checks

- The original [Python scan](../python/temporal_correctness/__init__.py)
  validates every row, finds the highest visible revision per event, then
  takes the maximum live event. The two native indexes agree with it on
  shared cutoffs.
- [DuckDB SQL](../checks/oracle.sql) ranks eligible rows in two windows.
  [Generated histories](../checks/test_oracles.py) compare complete source
  positions on independent cutoffs, then reverse, duplicate and shift the
  input. Rejections from validation are tested separately.
- [Native tests](../tests/index.rs) check structural sharing, extreme ticks,
  deletion and restoration, concurrent ownership, large batch scattering,
  absent entities and boundary lengths.
- [Frame tests](../checks/test_adapter.py) check preservation of nanoseconds,
  changes that clear a match, mutation of borrowed input buffers and matching
  output from Polars. [Audit tests](../checks/test_audit.py) launch the CLI,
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
REVISION_CASES=10000 python -m pytest checks/test_oracles.py -q \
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
