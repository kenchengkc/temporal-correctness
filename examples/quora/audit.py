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

from . import stack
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


def movements(dense: set[str], old: set[str], new: set[str]) -> dict[str, set[str]]:
    """Partition relevant hits by top-k membership before and after reranking."""
    return dict(
        recovered=(dense - old) & new,
        still_dropped=dense - old - new,
        newly_dropped=(dense & old) - new,
        lost_promotions=old - dense - new,
        retained_promotions=(old - dense) & new,
        new_promotions=new - dense - old,
    )


def _score(
    key: str, side: str, relevant: set[str], raw: dict[str, Any], recorded: dict[str, Any]
) -> tuple[float, float, float]:
    hits = [d["id"] for d in raw["hits"]]
    pool = [d["id"] for d in raw["candidates"]]
    if (
        raw["id"] != key
        or len(pool) != DEPTH
        or len(set(pool)) != DEPTH
        or len(hits) != K
        or len(set(hits)) != K
        or not set(hits) <= set(pool)
        or hits != [d["id"] for d in recorded["observed"]]
        or any(d["status"] != "visible" for d in recorded["observed"])
    ):
        raise ValueError(f"unexpected {side} ranking for {key}")
    result = quality(hits, relevant)
    metrics = recorded["metrics"]
    targets = [
        {"id": doc, "rank": rank} for rank, doc in enumerate(pool, 1) if doc in relevant
    ]
    if metrics["candidate_targets"] != targets:
        raise ValueError(f"{side} candidate ranks differ for {key}")
    expected = (*result, len(relevant.intersection(pool)) / len(relevant))
    actual = [metrics[m] for m in ("recall", "reciprocal_rank", "ndcg", "candidate_recall")]
    if not all(
        math.isclose(a, b, rel_tol=1e-13) for a, b in zip(actual, expected, strict=True)
    ):
        raise ValueError(f"{side} quality differs for {key}")
    return result


def audit(
    trial: Path,
    changes: Path,
    labels: dict[str, list[str]],
    *,
    paired: bool = False,
    diagnosis: Path | None = None,
) -> dict[str, Any]:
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
    totals: Counter[str] = Counter()
    groups: dict[str, list[int]] = {}
    displaced: dict[tuple[str, str], int | None] = {}
    with ExitStack() as stack:
        files = [changes, *(trial / "raw" / f"{side}.jsonl" for side in sides)]
        streams = [map(json.loads, stack.enter_context(path.open())) for path in files]
        for change, old, new in zip(*streams, strict=True):
            key = change["id"]
            if key not in labels or key in seen or change["eligible"] != labels[key]:
                raise ValueError(f"unexpected query or labels for {key}")
            seen.add(key)
            relevant = set(labels[key])
            if not paired and old["hits"] != old["candidates"][:K]:
                raise ValueError("baseline changed candidate order")
            if paired:
                if old["candidates"] != new["candidates"]:
                    raise ValueError(f"different candidate pools for {key}")
                group = key.rpartition(":")[0]
                if group and any(
                    doc["id"].rpartition(":")[0] != group for doc in old["candidates"]
                ):
                    raise ValueError(f"cross-forum candidate for {key}")
                groups.setdefault(group or "quora", []).append(len(seen) - 1)
            for side, raw in zip(sides, (old, new), strict=True):
                recorded = change[side]
                result = _score(key, side, relevant, raw, recorded)
                scores[side].append(result)
                for name, samples in times[side].items():
                    samples.append(raw[name])

            pool = [d["id"] for d in new["candidates"]]
            scores["before_rerank"].append(quality(pool[:K], relevant))
            old_labels = relevant.intersection(d["id"] for d in old["hits"])
            hits = [d["id"] for d in new["hits"]]
            new_labels = relevant.intersection(hits)
            if paired:
                dense = relevant.intersection(pool[:K])
                actual = movements(dense, old_labels, new_labels)
                expected = {
                    kind: [doc for doc in pool if doc in ids] for kind, ids in actual.items()
                }
                if change.get("reranking") != expected:
                    raise ValueError(f"reranking changes differ for {key}")
                totals.update({kind: len(ids) for kind, ids in actual.items()})
                if diagnosis is not None:
                    for doc in dense - old_labels:
                        displaced[key, doc] = (
                            hits.index(doc) + 1 if doc in new_labels else None
                        )
            lost = old_labels - new_labels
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
    if diagnosis is not None:
        original = json.loads(diagnosis.read_bytes())
        for depth in ("256", "128"):
            cases = original["trials"][depth]["losses"]
            cohort = {(r["query_id"], r["doc_id"]) for r in cases}
            if not paired or len(cases) != len(cohort) or cohort != displaced.keys():
                raise ValueError(
                    f"different displaced query/document pairs at {depth} probes"
                )
        report["new_ranks"] = [
            dict(query_id=q, doc_id=doc, rank=rank)
            for (q, doc), rank in sorted(displaced.items())
        ]
    if paired:
        report["movements"] = dict(totals)
        if len(groups) > 1:
            report["forums"] = {
                name: dict(
                    queries=len(indices),
                    **{
                        side: {
                            metric: fmean(scores[side][i][j] for i in indices)
                            for j, metric in enumerate(METRICS)
                        }
                        for side in sides
                    },
                )
                for name, indices in groups.items()
            }
    for name, values in scores.items():
        report[name] = dict(zip(METRICS, map(fmean, zip(*values, strict=True)), strict=True))
    pairs = list(zip(scores["baseline"], scores["challenger"], strict=True))
    report["change"] = {}
    for i, metric in enumerate(METRICS):
        deltas = [b[i] - a[i] for a, b in pairs]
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
    parser.add_argument("--dataset", choices=("quora", "cqadupstack"), default="quora")
    parser.add_argument("--paired-rerank", action="store_true")
    parser.add_argument(
        "--diagnosis", type=Path, help="verify original displaced pairs by ID"
    )
    args = parser.parse_args()
    if args.dataset == "cqadupstack":
        labels = stack.judgments(stack.dataset(args.cache))
    else:
        labels = judgments(dataset(args.cache), "test")
    print(
        json.dumps(
            audit(
                args.trial,
                args.changes,
                labels,
                paired=args.paired_rerank,
                diagnosis=args.diagnosis,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
