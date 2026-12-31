"""Rerank a fixed candidate pool using only the query, corpus and retrieved vectors."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .search import Candidate, K, _tokens


def common_terms(docs: Sequence[str]) -> set[str]:
    """Ignore words that occur in at least one in twenty titles in this corpus."""
    counts: Counter[str] = Counter()
    for doc in docs:
        counts.update(_tokens(doc))
    return {word for word, df in counts.items() if df * 20 >= len(docs)}


@dataclass(frozen=True)
class Policy:
    coverage: float = 0.15
    density: float = 0.4
    margin: float = 0.05


@dataclass(frozen=True)
class Features:
    coverage: list[float]
    density: list[float]


def coverage(
    query: str,
    docs: list[str],
    pool: list[Candidate],
    common: set[str],
) -> list[float]:
    words = _tokens(query) - common
    denominator = max(5, len(words))
    return [len(words & _tokens(docs[i])) / denominator for i, _ in pool]


def density(pool: list[Candidate], vectors: NDArray[np.float32]) -> list[float]:
    if len(pool) < 2:
        return [0.0] * len(pool)
    # Cosine similarity to the other candidates. One centroid avoids an O(n²) matrix.
    group = vectors[[i for i, _ in pool]]
    total = group.sum(axis=0)
    means = np.einsum("ij,ij->i", group, total - group) / (len(pool) - 1)
    result: list[float] = means.tolist()
    return result


def rerank(
    pool: list[Candidate],
    signals: Features,
    policy: Policy = Policy(),
    *,
    preserve_top_k: bool = False,
) -> list[int]:
    """Require a margin for entry, or only reorder the original first k candidates."""
    scores = [
        score
        + policy.coverage * coverage
        - policy.density * density
        - (policy.margin if position >= K else 0.0)
        for position, ((_, score), coverage, density) in enumerate(
            zip(pool, signals.coverage, signals.density, strict=True)
        )
    ]
    # Keep the same 50-candidate context for both policies, including density.
    size = min(K, len(pool)) if preserve_top_k else len(pool)
    order = sorted(range(size), key=scores.__getitem__, reverse=True)
    return [pool[j][0] for j in order[:K]]
