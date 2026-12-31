# Contributing to Revision Index

Run `python -m unittest` from the repository root.
It exercises the pure Python [reference and correction example](docs/reference.md) without
building the extension or installing dependencies.

## Set up a checkout

Use Python 3.11+, stable Rust (minimum 1.89) and Make. From the repository
root on Linux or macOS, run these commands.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
make test
```

`make test` runs the Rust suite, rebuilds the native extension in debug
mode and runs pytest. Python edits are live. After a Rust edit, you can
run `maturin develop --locked` to refresh just the extension.

## Work on one change

| Area | Source | Focused check |
| --- | --- | --- |
| Historical retrieval | [Rust index](src/retrieval.rs) · [Python API](python/revision_index/retrieval.py) | `cargo test --locked --test retrieval` |
| Disk search | [Scanner](src/scan.rs) · [Archive](python/revision_index/disk.py) | `python -m pytest -q tests/integration/test_disk_oracle.py` |
| Backfill plans | [Stage checks](python/revision_index/_stages.py) | `python -m pytest -q tests/integration/test_diagnosis.py` |
| Replay and reports | [Replay](python/revision_index/replay.py) · [Viewer](python/revision_index/report.html) | `python -m pytest -q tests/integration/test_report_snapshot.py` |
| Paired retrieval | [Comparison](python/revision_index/compare.py) · [Rollout checks](docs/compare.md) | `python -m pytest -q tests/integration/test_compare*.py` |
| Feature joins | [History](src/history.rs) · [Reference](python/temporal_correctness) | `cargo test --locked --test index` |
| Rolling features | [Rust operator](src/windows.rs) · [SQL oracle](checks/window_oracle.sql) | `cargo test --locked --test windows` |
| Python bindings | [PyO3](bindings/src) · [Package](python/revision_index) | `python -m pytest -q tests/integration/test_adapter.py` |

To preview the viewer on all 210 saved questions without downloading a
model, run `python -m examples.sklearn_history.report > study.html` and
open `study.html`. Add `--release 1.7.2` to inspect just the delayed batch.

Run `make site` to build the [public site](https://kenchengkc.github.io/temporal-correctness/) into `target/site`.
[The build](pages/build.py) takes every number on the home page from the
two standalone demos and the saved Faiss run.

## Before submitting

Run `make check` for the test suites, formatting, linting, strict type
checks and short offline examples. CI also tests the minimum Rust version,
release builds and installed wheels. The [workflow](.github/workflows/verify.yml)
shows the supported Python matrix.

For a bug fix, include a small failing case under [tests](tests). When
changing visibility or ranking, compare the actual source revisions with an
independent scan. See [verification](docs/verification.md) for the larger
checks and the reasoning behind them.

For performance changes, use `maturin develop --release --locked` before
timing Python. Include the workload, machine, baseline and repetitions.
Keep raw output under `target/benchmarks/`. The [benchmark guide](benchmarks)
links to the measurements behind the published results.
