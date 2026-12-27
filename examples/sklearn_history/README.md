# Replaying scikit-learn API search

A developer wants to keep a trained model fixed during pipeline fitting.
Searching the newest docs can surface `sklearn.frozen.FrozenEstimator` even
when the developer is using an earlier release. In this panel that symbol
first appears in 1.6.1. The opposite happens with
`sklearn.metrics.plot_roc_curve`, which disappears after 1.1.3.

## What changed when the clock was enforced?

A fixed MiniLM encoder embedded 30 questions and 864 revisions of API
summaries. We replayed the same questions against seven releases. The
[offline report](https://github.com/kenchengkc/temporal-correctness/raw/fc2773da53807576685d823663dff9adf132b0e6/docs/retrieval.html)
lets you inspect all 210 ranked lists. Search for `legacy-roc`. In 1.1.3
the older plotting function ranks first. By the final snapshot it is gone,
so no amount of searching that snapshot will recover it.

| Comparison at k = 5 | Count |
| --- | ---: |
| Final-snapshot hits unavailable at query time | 458 / 1,050 |
| Queries containing at least one such hit | 153 / 210 |
| Queries with a changed ordered ranking | 157 / 210 |
| Final vs historical overlap if we compare document IDs alone | 877 / 1,050 |
| Overlap when the exact revision must match too | 581 / 1,050 |
| Queries with a visible designated target | 157 / 210 |
| Target found after filtering the latest top five | 101 / 157 |
| Target found with historical search | 146 / 157 |

An ID-only evaluation gives credit for **296 hits with the wrong
revision**. Four queries change ranking even though every hit from the
final list passes the timestamp check. A different document can rise into
the top five when its earlier text is restored.

### Does overfetching fix it?

We ranked two candidate pools by exact inner product. For each pool and
depth we kept the first five candidates whose ID and revision were active
at the cutoff. The latest pool contains only the 468 live rows from 1.7.2.
The archive pool contains all 864 non-deletion versions, including ones
that never coexisted. Both filters have access to the true history.

| Pool | Candidates before filtering | Filled slots | Exact overlap out of 1,050 | Target found out of 157 |
| --- | ---: | ---: | ---: | ---: |
| Latest | 5 | 592 | 581 | 101 |
| Latest | 10 | 854 | 641 | 101 |
| Latest | 25 | 1,036 | 641 | 103 |
| Latest | 468 (all) | 1,050 | 641 | 103 |
| Archive | 5 | 487 | 487 | 141 |
| Archive | 10 | 883 | 883 | 146 |
| Archive | 25 | 1,050 | 1,050 | 146 |
| Historical search | All visible rows | 1,050 | 1,050 | 146 |

Filling every slot hides the 409 historical versions that the latest pool
cannot supply. Searching the whole archive with a depth of 25 happened to
recover all historical results here. There is no universal depth bound
short of the entire archive. Many superseded versions of one highly relevant
document can outrank the active one. [Why the tree avoids that failure](../../docs/retrieval-design.md).

The [raw measurements](results.json) include per-release counts. The
[study code](study.py) independently rebuilds every snapshot by scanning
revisions, orders the full score matrix and checks the original row positions
and scores from Rust. It also audits a trace of those rebuilt results.
A separate [Faiss experiment](FAISS.md) checks the same comparison through
a second retrieval implementation.

## Preview the report offline

After installing the project, render the [saved rankings](report.json.gz)
with the current HTML template. This needs no model, network or ML packages.

```sh
python -m examples.sklearn_history.report > study.html
```

Open `study.html` in a browser. Only the report data is stored in the
checkout. The download above preserves the original viewer. There is no
need to regenerate the data when editing the template.

## Reproduce the experiment

These are the Linux CPU commands for Python 3.12. Start in a fresh virtual
environment with Rust 1.89+ installed. Use an unused output directory.
The first build fetches about 140 MB of model and corpus files in addition
to the Python packages. Keep `.replay-cache` to run offline afterward.

```sh
python -m pip install .
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r examples/sklearn_history/requirements.txt
python -m examples.sklearn_history sklearn-run
python -m examples.sklearn_history.study sklearn-run --check
revision-replay sklearn-run/documents.jsonl sklearn-run/queries.jsonl \
  --title 'scikit-learn docs · MiniLM' --unix-seconds \
  --versions sklearn-run/versions.json --html sklearn-run/report.html \
  --out sklearn-run/report.json
```

To compare a rerun to the saved rankings, run
`gzip -dc examples/sklearn_history/report.json.gz | cmp - sklearn-run/report.json`.
The snapshot is the CLI's JSON output compressed with `gzip -n -9`.

[The encoder](__main__.py) pins the
[MiniLM checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
and checks each downloaded file before loading local safetensors. The same
six-layer model encodes both sides, truncating at 256 tokens, averaging
non-padding token representations and L2-normalizing the 384 coordinates.
CPU inference runs with dropout off, two threads and batches of 16.
Revision Index widens each float32 pair to float64 before multiplication
and adds the products in coordinate order. The NumPy reference uses
cumulative sums to enforce that order.

Two runs in separate environments on the same Linux x86-64 host with CPython 3.12.16 produced
byte-identical embedding files and HTML reports. Different hardware or
library versions can shift scores near ties. Run the study without
`--check` to print your own counts. The offline CI test verifies the
saved rankings against questions, release clocks and aggregate counts.
It also checks that rendering the current viewer preserves those rankings.

## Reconstruct the corpus

From the repository root, the following command uses only Python 3.11+
and the standard library. It downloads seven source distributions (about
50 MB in total) into a local cache. Omit `--verify-pypi` to reuse a populated
cache offline.

```sh
python -m examples.sklearn_history.corpus .replay-cache --verify-pypi
```

[The manifest](sources.json) pins each archive URL, SHA-256 digest and UTC
upload time from the release's [PyPI JSON record](https://pypi.org/pypi/scikit-learn/1.7.2/json).
Every run checks the digests before parsing, including cache hits. The
optional live check compares all seven records against PyPI. If a cached file
is corrupt, remove that archive and rerun.

| Snapshot | Source upload (UTC date) | Active IDs | New or edited | Removed | Targets present |
| --- | --- | ---: | ---: | ---: | ---: |
| 1.1.3 | 2022-10-26 | 449 | 449 | 0 | 18 |
| 1.2.2 | 2023-03-09 | 447 | 78 | 6 | 18 |
| 1.3.2 | 2023-10-23 | 451 | 98 | 0 | 20 |
| 1.4.2 | 2024-04-09 | 453 | 92 | 0 | 22 |
| 1.5.2 | 2024-09-11 | 458 | 49 | 2 | 25 |
| 1.6.1 | 2025-01-10 | 468 | 46 | 0 | 27 |
| 1.7.2 | 2025-09-09 | 468 | 52 | 0 | 27 |

### What a revision means

1. [The extractor](corpus.py) parses Python syntax without installing,
   importing or running scikit-learn. It starts with literal `__all__` lists
   in public `sklearn.<module>` packages and modules. It follows static
   `from` imports to documented top-level classes and functions. Dynamic
   exports, compiled extensions, methods and undocumented definitions fall
   outside this sample.
2. Each ID is a public import path, so moving an implementation between
   private modules keeps the ID stable. The retrieval text is that ID, a
   newline and the first 96 whitespace-normalized words of the docstring.
   Sphinx markup and punctuation remain. The summary helps find an API and
   may omit relevant details from the full page.
3. The release number in the panel, starting at 1, determines revision order.
   Only a changed summary creates a new live row. A disappearing ID emits a
   deletion, and its return creates a new live row even if the old text
   returns verbatim. The seven snapshots yield 476 distinct IDs, 864 live
   revisions and 8 deletion records. A result marked revision 1 can still be
   current in snapshot 7.
4. A snapshot becomes visible at the first whole Unix second at or after
   its source archive upload. This models a system ingesting just these seven
   archives, with no indexing delay. Earlier wheels, development branches,
   other releases and publication of the hosted docs have their own clocks.

### Interpreting the questions

[Thirty original questions](questions.json) target one specific public
symbol each. Fifteen targets are present throughout, twelve first appear
later and three disappear. Replaying the same questions at every snapshot
produces 210 probes. Of these, 157 have their designated target in the
corpus and 53 do not. Alternative ways to solve the task may exist even
when the designated API is absent.

The panel deliberately includes API changes. Its results measure retrieval
on these questions, with no claim about the frequency of such changes in
production. A future document can contain an old fact. For example, the
sampled `TimeSeriesSplit` summary changed by one punctuation mark between
1.3.2 and 1.4.2. An unavailable revision is a provenance violation even if
its inclusion would leave a generated answer unchanged. The experiment
isolates document visibility with a fixed encoder. It cannot establish what
that encoder learned during pretraining.

### Data handling

The extractor sends requests for public artifacts and optional metadata
only. It keeps downloaded archives locally. The scikit-learn developers'
source archives and documentation retain their own terms, given in each
archive's [COPYING](https://github.com/scikit-learn/scikit-learn/blob/1.7.2/COPYING)
file. The repository contains the extraction code, pins and original
questions. Keep caches and private retrieval inputs out of version control.
