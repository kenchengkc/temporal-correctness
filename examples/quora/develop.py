"""Sweep index depth and reranking on development judgments only."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns
from typing import Any

from .data import dataset, texts
from .search import K, load_index, overlap, search, select

WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.4)


def percentiles(values: list[int]) -> dict[str, int]:
    ordered = sorted(values)
    return {f"p{p}": ordered[(p * len(values) - 1) // 100] for p in (50, 95, 99)}


def quality(ranked: list[str], relevant: set[str]) -> tuple[float, float, float]:
    """Independent binary gain calculation for testing the production evaluator."""
    positions = [i for i, key in enumerate(ranked, 1) if key in relevant]
    recall = len(positions) / len(relevant)
    reciprocal = 1 / positions[0] if positions else 0.0
    gain = sum(1 / math.log2(i + 1) for i in positions)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(K, len(relevant))))
    return recall, reciprocal, gain / ideal


def evaluate(
    root: Path,
    probes: int,
    docs: dict[str, str],
    queries: dict[str, str],
    roster: list[dict[str, Any]],
) -> dict[str, Any]:
    index = load_index(root, probes)
    keys, passages = list(docs), list(docs.values())
    for row in roster[:25]:
        search(index, row["vector"])
    times = []
    scores: dict[float, list[tuple[float, float, float]]] = {w: [] for w in WEIGHTS}
    candidate_recalls = []
    for row in roster:
        relevant = set(row["relevant"])
        start = perf_counter_ns()
        pool = search(index, row["vector"])
        times.append(perf_counter_ns() - start)
        candidate_recalls.append(sum(keys[i] in relevant for i, _ in pool) / len(relevant))
        lexical = overlap(queries[row["id"]], passages, pool)
        for weight in WEIGHTS:
            ids = [keys[i] for i in select(pool, lexical, weight)]
            scores[weight].append(quality(ids, relevant))
    rankings = []
    for weight, values in scores.items():
        recalls, reciprocal_ranks, gains = zip(*values, strict=True)
        rankings.append(
            dict(
                weight=weight,
                recall=fmean(recalls),
                mrr=fmean(reciprocal_ranks),
                ndcg=fmean(gains),
            )
        )
    return dict(
        queries=len(roster),
        probes=probes,
        search_ns=percentiles(times),
        candidate_recall=fmean(candidate_recalls),
        rankings=rankings,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".replay-cache"))
    args = parser.parse_args()
    source = dataset(args.cache)
    docs, queries = texts(source, "corpus"), texts(source, "queries")
    with (args.root / "dev.jsonl").open() as f:
        roster = list(map(json.loads, f))
    for probes in (0, 1, 4, 16, 32, 64, 128, 256):
        print(json.dumps(evaluate(args.root, probes, docs, queries, roster)), flush=True)


if __name__ == "__main__":
    main()
