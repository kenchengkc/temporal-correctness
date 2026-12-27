"""Check every historical top-k against a rebuilt snapshot and vary candidate depth."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from revision_index.replay import Query, Reference, replay, summarize
from revision_index.retrieval import MAX_TICK, Document, VectorIndex

from .corpus import sources

K = 5
DEPTHS = (5, 10, 25, 100, None)


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def _snapshot(rows: list[Document], t: int) -> set[int]:
    # Direct independent rebuild for every cutoff. Resolve tombstones before
    # ranking, with no use of native time windows or the audit catalog.
    chosen: dict[str, int] = {}
    for i, d in enumerate(rows):
        if d.available_at is not None and d.available_at <= t:
            if d.id not in chosen or d.revision > rows[chosen[d.id]].revision:
                chosen[d.id] = i
    return {i for i in chosen.values() if rows[i].vector is not None}


def _compare(
    rows: list[Document], queries: list[Query], index: VectorIndex
) -> tuple[dict[str, list[Reference]], list[dict[str, Any]]]:
    final = _snapshot(rows, MAX_TICK)
    live = [i for i, d in enumerate(rows) if d.vector is not None]
    matrix = np.asarray([rows[i].vector for i in live], dtype=np.float32).astype(np.float64)
    counts = {
        (pool, n): {"returned": 0, "overlap": 0, "target_hits": 0}
        for pool in ("latest", "archive")
        for n in DEPTHS
    }
    trace: dict[str, list[Reference]] = {}
    for q in queries:
        visible = _snapshot(rows, q.cutoff)
        vector = np.asarray(q.vector, dtype=np.float32).astype(np.float64)
        # Ordered binary64 accumulation, so even a small score discrepancy fails.
        scores = np.cumsum(matrix * vector, axis=1)[:, -1]
        ranked = [
            live[j]
            for j in sorted(
                range(len(live)),
                key=lambda j: (-scores[j], rows[live[j]].id, -rows[live[j]].revision),
            )
        ]
        score = dict(zip(live, scores.tolist(), strict=True))
        current = [i for i in ranked if i in final]
        expected = [i for i in ranked if i in visible][:K]
        for t, positions in [(q.cutoff, expected), (MAX_TICK, current[:K])]:
            hits = index.search(vector, cutoff=t, k=K)
            if [(h.row, h.score) for h in hits] != [(i, score[i]) for i in positions]:
                raise RuntimeError(f"reference mismatch for {q.id} at {t}")
        trace[q.id] = [Reference(rows[i].id, rows[i].revision) for i in expected]
        for (pool, n), c in counts.items():
            candidates = current if pool == "latest" else ranked
            kept = [i for i in candidates[:n] if i in visible][:K]
            c["returned"] += len(kept)
            c["overlap"] += len(set(kept).intersection(expected))
            c["target_hits"] += any(rows[i].id in q.relevant for i in kept)
    return trace, [dict(pool=p, depth=n, **c) for (p, n), c in counts.items()]


def study(path: Path) -> dict[str, Any]:
    docs = [Document(**d) for d in _load(path / "documents.jsonl")]
    queries = [Query(**q) for q in _load(path / "queries.jsonl")]
    index = VectorIndex(docs, dimension=384)
    report = replay(index, queries, k=K)
    trace, curves = _compare(docs, queries, index)
    totals = summarize(report)
    control = summarize(replay(index, queries, k=K, observed=trace))
    if control["observed_invalid"] or control["observed_overlap"] != totals["as_of_hits"]:
        raise RuntimeError("rebuilt run failed its own lineage check")
    if curves[0]["overlap"] != totals["filtered_overlap"]:
        raise RuntimeError("post-filter control disagrees")
    if curves[-1]["overlap"] != totals["as_of_hits"]:
        raise RuntimeError("exhaustive archive control disagrees")
    by_release = []
    for s in sources():
        part = report.copy()
        part["queries"] = [q for q in report["queries"] if q["snapshot"] == s.version]
        by_release.append({"version": s.version, **summarize(part)})
    return {
        "k": K,
        "index": index.stats,
        "totals": totals,
        "by_release": by_release,
        "candidate_depth": curves,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true", help="compare to published counts")
    args = parser.parse_args(argv)
    result = study(args.directory)
    if args.check:
        baseline = json.loads(Path(__file__).with_name("results.json").read_bytes())
        if result != baseline:
            raise SystemExit("counts differ from results.json")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
