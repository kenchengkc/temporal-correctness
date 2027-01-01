# Run in an activated environment with the dev extra installed.
.PHONY: test check lint-rust lint-python site smoke

test:
	cargo test --locked
	maturin develop --locked
	python -m pytest -q

check: test lint-rust lint-python
	$(MAKE) smoke

lint-rust:
	cargo fmt --all --check
	cargo clippy --locked --workspace --all-targets -- -D warnings
	RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps

lint-python:
	ruff check .
	ruff format --check .
	python -m mypy --strict python tests checks benchmarks examples pages replay.py

# Build the public site into target/site.
site:
	python -m pages.build target/site
	python -m pages.check target/site

# Exercise the installed package, including in CI where tests run against a wheel.
smoke:
	@set -eu; work=$$(mktemp -d); trap 'rm -rf "$$work"' EXIT; \
	d=examples/retrieval; \
	revision-replay "$$d/documents.jsonl" "$$d/queries.jsonl" -k 2 \
	  --mlflow "$$d/traces.jsonl" --retriever retrieve --candidate-span search \
	  --readiness "$$d/ready.jsonl" --min-searchable-recall 0.6 --html "$$work/traced.html"; \
	revision-replay "$$d/documents.jsonl" "$$d/queries.jsonl" -k 2 \
	  --run "$$d/run.jsonl" --min-recall 1 --html "$$work/report.html"; \
	revision-archive build "$$d/documents.jsonl" "$$work/demo.ri" --dimension 2; \
	revision-coverage "$$work/demo.ri" "$$d/queries.jsonl" --archive -k 2 \
	  --baseline "$$d/served.jsonl" --challenger "$$d/challenger.jsonl"; \
	revision-compare "$$work/demo.ri" "$$d/queries.jsonl" --archive --verify -k 2 \
	  --baseline "$$d/served.jsonl" --challenger "$$d/challenger.jsonl" \
	  --readiness "$$d/ready.jsonl" --max-recall-drop 0 --max-target-losses 1 \
	  --html "$$work/comparison.html" --html-limit 2 --by-snapshot "$$work/groups.jsonl"; \
	revision-replay "$$work/demo.ri" "$$d/queries.jsonl" --archive --verify --batch-size 2 \
	  -k 2 --run "$$d/run.jsonl" --min-recall 1 --jsonl "$$work/rows.jsonl"
	python -m checks.exhaustive_disk --slots 3 --group 73
	python -m checks.backfill
	python -m benchmarks.windows --repeats 1
	python -m benchmarks.disk smoke --verify --repeats 1 --batches 16 64
	python -m benchmarks.bounds smoke --repeats 1
	python -m benchmarks.trace --check-rows
	python -m benchmarks.trace --mlflow --check-rows
	python -m examples.vintages --all-orders
	python -m examples.vintages.snapshot --check
	python -m benchmarks.compare smoke --repeats 1
	python -m benchmarks.aggregate smoke --repeats 1
