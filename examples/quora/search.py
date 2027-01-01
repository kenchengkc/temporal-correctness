"""Faiss candidate search and optional lexical reranking of duplicate questions."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from .data import DIMENSION

K = 10
DEPTH = 50
LISTS = 2048
Candidate = tuple[int, float]


def build_ivf(root: Path) -> None:
    import faiss

    dest = root / "ivf.faiss"
    if dest.exists():
        raise FileExistsError(dest)
    faiss.omp_set_num_threads(1)
    matrix = np.load(root / "corpus.npy", mmap_mode="r")
    index = faiss.IndexIVFFlat(
        faiss.IndexFlatIP(DIMENSION), DIMENSION, LISTS, faiss.METRIC_INNER_PRODUCT
    )
    index.train(matrix)
    index.add(matrix)
    faiss.write_index(index, str(dest))


def load_index(
    root: Path,
    probes: int,
    bounds: tuple[int, int] | None = None,
    *,
    reconstruct: bool = False,
) -> Any:
    import faiss

    faiss.omp_set_num_threads(1)
    if probes == 0:
        index = faiss.IndexFlatIP(DIMENSION)
        matrix = np.load(root / "corpus.npy", mmap_mode="r")
        index.add(matrix[slice(*bounds)] if bounds is not None else matrix)
    else:
        if bounds is not None:
            raise ValueError("partitioned search requires the full corpus")
        index = faiss.read_index(str(root / "ivf.faiss"))
        index.nprobe = probes
        if reconstruct:
            # build_ivf adds consecutive IDs. Map each back to its uncompressed vector.
            index.make_direct_map()
    return index


def search(index: Any, vector: list[float]) -> list[Candidate]:
    scores, positions = index.search(np.asarray([vector], dtype=np.float32), DEPTH)
    return [
        (int(i), float(s)) for i, s in zip(positions[0], scores[0], strict=True) if i >= 0
    ]


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold()))


def overlap(query: str, docs: list[str], candidates: list[Candidate]) -> list[float]:
    words = _tokens(query)
    result = []
    for i, _ in candidates:
        terms = _tokens(docs[i])
        union = len(words | terms)
        result.append(len(words & terms) / union if union else 0.0)
    return result


def select(candidates: list[Candidate], lexical: list[float], weight: float) -> list[int]:
    if not weight:
        return [i for i, _ in candidates[:K]]
    # Python's stable sort keeps search order on a tie.
    ranked = sorted(
        zip(candidates, lexical, strict=True),
        key=lambda pair: pair[0][1] + weight * pair[1],
        reverse=True,
    )
    return [i for (i, _), _ in ranked[:K]]
