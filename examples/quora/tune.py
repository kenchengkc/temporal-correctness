"""Measure the guarded reranker on fixed Quora development candidate lists."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from .data import dataset, judgments, texts
from .develop import quality
from .rerank import Features, Policy, common_terms, coverage, density, rerank
from .search import K, load_index, overlap, search, select


@dataclass
class Scores:
    values: list[tuple[float, float, float]] = field(default_factory=list)
    drops: int = 0
    promotions: int = 0

    def add(self, hits: list[str], relevant: set[str], dense: set[str]) -> None:
        self.values.append(quality(hits, relevant))
        found = relevant.intersection(hits)
        self.drops += len(dense - found)
        self.promotions += len(found - dense)

    def summary(self) -> dict[str, Any]:
        recall, mrr, ndcg = map(fmean, zip(*self.values, strict=True))
        return dict(
            recall=recall, mrr=mrr, ndcg=ndcg, drops=self.drops, promotions=self.promotions
        )


def sweep(root: Path, cache: Path) -> dict[str, Any]:
    source = dataset(cache)
    docs, questions = texts(source, "corpus"), texts(source, "queries")
    ids, passages = list(docs), list(docs.values())
    labels = judgments(source, "dev")
    index = load_index(root, 128)
    matrix = np.load(root / "corpus.npy", mmap_mode="r")
    common = common_terms(passages)
    grid = [
        Policy(coverage, density, margin)
        for coverage, density, margin in product(
            (0.1, 0.12, 0.15), (0.25, 0.35, 0.4, 0.5), (0.025, 0.03, 0.04, 0.05)
        )
    ]
    ablations = {
        "without_margin": Policy(margin=0),
        "without_coverage": Policy(coverage=0),
        "without_density": Policy(density=0),
    }
    control = Scores()
    scores = {p: Scores() for p in [*grid, *ablations.values()]}
    with (root / "dev.jsonl").open() as roster:
        for row, key in zip(map(json.loads, roster), labels, strict=True):
            if row["id"] != key or row["relevant"] != labels[key]:
                raise ValueError("expected the official development roster in order")
            relevant = set(labels[key])
            query = questions[key]
            pool = search(index, row["vector"])
            dense = relevant.intersection(ids[i] for i, _ in pool[:K])
            before = select(pool, overlap(query, passages, pool), 0.1)
            control.add([ids[i] for i in before], relevant, dense)
            group = matrix[[i for i, _ in pool]]
            signals = Features(coverage(query, passages, pool, common), density(group))
            for policy, summary in scores.items():
                after = rerank(pool, signals, policy)
                summary.add([ids[i] for i in after], relevant, dense)
    return dict(
        queries=len(labels),
        probes=128,
        jaccard=control.summary(),
        ablations={name: scores[p].summary() for name, p in ablations.items()},
        grid=[asdict(p) | scores[p].summary() for p in grid],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".replay-cache"))
    args = parser.parse_args()
    print(json.dumps(sweep(args.root, args.cache), indent=2))


if __name__ == "__main__":
    main()
