"""Cross-check a live rollout against the official labels and isolate reranking effects."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from .data import dataset, judgments
from .develop import percentiles, quality
from .search import DEPTH, K

METRICS = ("recall", "mrr", "ndcg")


def paired_interval(deltas: list[float]) -> list[float]:
    """Percentile interval for a paired mean change, resampling query IDs."""
    values = np.asarray(deltas)
    rng = np.random.default_rng(42)
    means = np.concatenate(
        [rng.choice(values, (20, len(values))).mean(axis=1) for _ in range(100)]
    )
    bounds: list[float] = np.quantile(means, [0.025, 0.975]).tolist()
    return bounds


def audit(trial: Path, changes: Path, labels: dict[str, list[str]]) -> dict[str, Any]:
    """Live writes both files in roster order. The exporter may read in another order."""
    sides = ("baseline", "challenger")
    scores: dict[str, list[tuple[float, float, float]]] = {
        stage: [] for stage in (*sides, "before_rerank")
    }
    times: dict[str, dict[str, list[int]]] = {
        side: {key: [] for key in ("encode_ns", "search_ns", "select_ns", "elapsed_ns")}
        for side in sides
    }
    losses: Counter[str] = Counter(
        missing_from_pool=0, dropped_from_pool=0, same_first_rank_queries=0
    )
    seen: set[str] = set()
    with ExitStack() as stack:
        files = [changes, *(trial / "raw" / f"{side}.jsonl" for side in sides)]
        streams = [map(json.loads, stack.enter_context(path.open())) for path in files]
        for change, old, new in zip(*streams, strict=True):
            key = change["id"]
            if key not in labels or key in seen or change["eligible"] != labels[key]:
                raise ValueError(f"unexpected query or labels for {key}")
            seen.add(key)
            relevant = set(labels[key])
            for side, raw in zip(sides, (old, new), strict=True):
                recorded = change[side]
                hits = [d["id"] for d in raw["hits"]]
                pool = [d["id"] for d in raw["candidates"]]
                if (
                    raw["id"] != key
                    or len(pool) != DEPTH
                    or len(hits) != K
                    or hits != [d["id"] for d in recorded["observed"]]
                    or any(d["status"] != "visible" for d in recorded["observed"])
                ):
                    raise ValueError(f"unexpected {side} ranking for {key}")
                if side == "baseline" and hits != pool[:K]:
                    raise ValueError("baseline changed candidate order")
                result = quality(hits, relevant)
                metrics = recorded["metrics"]
                targets = [
                    {"id": doc, "rank": rank}
                    for rank, doc in enumerate(pool, 1)
                    if doc in relevant
                ]
                if metrics["candidate_targets"] != targets:
                    raise ValueError(f"{side} candidate ranks differ for {key}")
                expected = (*result, len(relevant.intersection(pool)) / len(relevant))
                actual = [
                    metrics[m]
                    for m in ("recall", "reciprocal_rank", "ndcg", "candidate_recall")
                ]
                if not all(
                    math.isclose(a, b, rel_tol=1e-13)
                    for a, b in zip(actual, expected, strict=True)
                ):
                    raise ValueError(f"{side} quality differs for {key}")
                scores[side].append(result)
                for name, samples in times[side].items():
                    samples.append(raw[name])

            pool = [d["id"] for d in new["candidates"]]
            scores["before_rerank"].append(quality(pool[:K], relevant))
            old_labels = relevant.intersection(d["id"] for d in old["hits"])
            lost = old_labels.difference(d["id"] for d in new["hits"])
            if set(change["lost_labels"]) != lost or len(change["lost_labels"]) != len(lost):
                raise ValueError(f"lost labels differ for {key}")
            losses["missing_from_pool"] += len(lost.difference(pool))
            losses["dropped_from_pool"] += len(lost.intersection(pool))
            if (
                lost
                and change["baseline"]["target_rank"] == change["challenger"]["target_rank"]
            ):
                losses["same_first_rank_queries"] += 1
    if seen != labels.keys():
        raise ValueError("missing test queries")
    report: dict[str, Any] = {"queries": len(seen), "lost_labels": dict(losses)}
    for name, values in scores.items():
        report[name] = dict(zip(METRICS, map(fmean, zip(*values, strict=True)), strict=True))
    paired = list(zip(scores["baseline"], scores["challenger"], strict=True))
    report["change"] = {}
    for i, metric in enumerate(METRICS):
        deltas = [b[i] - a[i] for a, b in paired]
        report["change"][metric] = dict(
            mean=fmean(deltas),
            interval_95=paired_interval(deltas),
            improved=sum(d > 0 for d in deltas),
            declined=sum(d < 0 for d in deltas),
        )
    report["timings"] = {
        side: {key: percentiles(values) for key, values in stage.items()}
        for side, stage in times.items()
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("changes", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".replay-cache"))
    args = parser.parse_args()
    labels = judgments(dataset(args.cache), "test")
    print(json.dumps(audit(args.trial, args.changes, labels), indent=2))


if __name__ == "__main__":
    main()
