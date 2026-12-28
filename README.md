# Revision Index demo

[Download report.html](https://github.com/kenchengkc/temporal-correctness/raw/demo/report.html)
and open it locally. Select release **1.7.2** and set the backfill budget to
**15** to reproduce the preview.

![Recall by release and backfill budget](preview.png)

This branch holds generated files. The [source](https://github.com/kenchengkc/temporal-correctness/tree/main)
and [experiment](https://github.com/kenchengkc/temporal-correctness/blob/main/examples/sklearn_history/FAISS.md)
are on `main`. To rebuild the demo after installing the project, run

```sh
python -m examples.sklearn_history.report > report.html
```
