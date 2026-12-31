# Benchmarks

Run these from the checkout with the [development environment](../CONTRIBUTING.md)
or install the benchmark dependencies with `python -m pip install '.[bench]'`.
The small checks below use synthetic data and run offline.

```sh
python -m benchmarks.disk smoke --verify --repeats 1
python -m benchmarks.windows --repeats 1
python -m benchmarks.bounds smoke --repeats 1
python -m benchmarks.trace --check-rows
python -m benchmarks.rollout --mlflow --html-limit 100
python -m benchmarks.compare smoke --repeats 1
python -m benchmarks.aggregate smoke --repeats 1
```

| Question | Method and results |
| --- | --- |
| Can two runs at 99% recall hide 10,000 regressions? | [Paired checks at one million queries](rollout.md) |
| How much memory does a large corpus need? | [Archive construction, scanning and verification](disk.md) |
| Can the archive skip revisions between query dates? | [Sparse cutoffs](disk.md#sparse-cutoffs) |
| What happens as the number of queries grows? | [Replay and trace alignment](trace.md) |
| How much does uncertain release timing cost? | [Interval audit and DuckDB](bounds.md) |
| When is a batch faster than a single query? | [Rust scanner](scan.md) |
| How does history depth affect retrieval? | [Interval tree versus per-document search](retrieval.md) |
| How much memory do rolling features use? | [Revision windows and SQL](aggregate.md) |
| How fast are feature lookups? | [Rust, Polars and DuckDB](joins.md) |

Keep local runs in an ignored directory such as `target/benchmarks/`. Record
the commit, environment, workload and repetitions when reporting a change.
