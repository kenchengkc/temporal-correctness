"""Measure candidate density from Faiss and a reference matrix on the same searches."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns

import numpy as np

from . import stack
from .develop import percentiles
from .rerank import density
from .search import load_index, search


def compare(
    root: Path, roster: Path, reference: Path, forums: dict[str, tuple[int, int]] | None
) -> dict[str, object]:
    matrix = np.load(reference, mmap_mode="r")
    cached = lru_cache(maxsize=len(stack.FORUMS))(load_index)
    elapsed: dict[str, list[int]] = {"faiss": [], "mmap": []}
    faults = dict.fromkeys(elapsed, 0)
    with roster.open(encoding="utf-8") as stream:
        for i, row in enumerate(map(json.loads, stream)):
            bounds = None if forums is None else forums[row["id"].split(":", 1)[0]]
            offset = bounds[0] if bounds else 0
            index = cached(root, 0 if bounds else 128, bounds, reconstruct=True)
            pool = search(index, row["vector"])
            positions = [j for j, _ in pool]
            global_ids = [offset + j for j in positions]
            # Alternate which lookup follows search directly. Neither includes search time.
            groups = {}
            means = {}
            for source in ("mmap", "faiss") if i % 2 else ("faiss", "mmap"):
                before = getrusage(RUSAGE_SELF).ru_majflt
                start = perf_counter_ns()
                vectors = (
                    index.reconstruct_batch(positions)
                    if source == "faiss"
                    else matrix[global_ids]
                )
                values = density(vectors)
                elapsed[source].append(perf_counter_ns() - start)
                faults[source] += getrusage(RUSAGE_SELF).ru_majflt - before
                groups[source] = vectors
                means[source] = values
            if (
                not np.array_equal(groups["faiss"], groups["mmap"])
                or means["faiss"] != means["mmap"]
            ):
                raise ValueError(f"candidate vectors or density differ on row {i + 1}")
    if not elapsed["faiss"]:
        raise ValueError("empty roster")
    return {
        "queries": len(elapsed["faiss"]),
        "major_faults": faults,
        "lookup_and_density_ns": {k: percentiles(v) for k, v in elapsed.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("roster", type=Path)
    parser.add_argument("reference", type=Path, help="corpus.npy or a separate copy of it")
    parser.add_argument("--stack-cache", type=Path, help="CQADupStack cache for forum search")
    args = parser.parse_args()
    forums = None
    if args.stack_cache:
        docs, _, _ = stack.load(stack.dataset(args.stack_cache))
        forums = stack.ranges(list(docs))
    print(json.dumps(compare(args.root, args.roster, args.reference, forums), indent=2))


if __name__ == "__main__":
    main()
