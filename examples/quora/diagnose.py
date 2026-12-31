"""Replay the original Jaccard trials to explain losses at the final cutoff."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

from .data import DIGEST, dataset, judgments, texts
from .search import DEPTH, LISTS, K, load_index, overlap, search

WEIGHT = 0.1


def _verify(row: dict[str, Any], key: str, candidates: list[str], hits: list[str]) -> None:
    if row["id"] != key or row["cutoff"] != 0:
        raise ValueError(f"unexpected query or cutoff for {key}")
    for name, ids in (("candidates", candidates), ("hits", hits)):
        if row[name] != [{"id": d, "revision": 1} for d in ids]:
            raise ValueError(f"{name} differ from replay for {key}")


@dataclass
class Diagnosis:
    missing: int = 0
    already_below_cutoff: int = 0
    gained: int = 0
    demoted: int = 0
    promoted: Counter[int] = field(default_factory=Counter)
    losses: list[dict[str, Any]] = field(default_factory=list)

    def observe(
        self,
        key: str,
        relevant: set[str],
        baseline: list[str],
        candidates: list[str],
        scores: list[float],
        lexical: list[float],
        raw: dict[str, Any],
    ) -> None:
        """Separate search errors from changes to the same candidate list."""
        # Reconstruct all 50 ranks under the original rule, including the rejected tail.
        adjusted = [s + WEIGHT * j for s, j in zip(scores, lexical, strict=True)]
        order = sorted(range(len(candidates)), key=adjusted.__getitem__, reverse=True)
        selected = order[:K]
        hits = [candidates[i] for i in selected]
        _verify(raw, key, candidates, hits)
        before = relevant.intersection(candidates[:K])
        after = relevant.intersection(hits)
        lost = relevant.intersection(baseline).difference(after)
        self.missing += len(lost.difference(candidates))
        self.already_below_cutoff += len(lost.intersection(candidates[K:]))
        self.gained += len(after.difference(baseline))
        self.demoted += len(before - after)
        self.promoted.update(i + 1 for i in selected if i >= K and candidates[i] in relevant)

        for i, doc in enumerate(candidates[:K]):
            if doc not in lost:
                continue
            # The last qualifier can itself be an incumbent. Compare separately with
            # the weakest entrant from outside the original top k, even for a tie.
            entrant = next(j for j in reversed(selected) if j >= K)
            self.losses.append(
                dict(
                    query_id=key,
                    doc_id=doc,
                    rank_before=i + 1,
                    rank_after=order.index(i) + 1,
                    cutoff_gap=adjusted[selected[-1]] - adjusted[i],
                    entrant_id=candidates[entrant],
                    entrant_rank=entrant + 1,
                    entrant_relevant=candidates[entrant] in relevant,
                    vector_lead=scores[i] - scores[entrant],
                    overlap_before=lexical[i],
                    overlap_entrant=lexical[entrant],
                    bonus_deficit=WEIGHT * (lexical[entrant] - lexical[i]),
                )
            )

    def pairs(self) -> set[tuple[str, str]]:
        return {(r["query_id"], r["doc_id"]) for r in self.losses}

    def summary(self) -> dict[str, Any]:
        return dict(
            missing_from_pool=self.missing,
            already_below_cutoff=self.already_below_cutoff,
            gained_over_exhaustive=self.gained,
            demoted_by_reranking=self.demoted,
            promoted_by_reranking=self.promoted.total(),
            promoted_from=dict(sorted(self.promoted.items())),
            displaced=len(self.losses),
            affected_queries=len({q for q, _ in self.pairs()}),
            bonus_overcame_lead=sum(
                0 < r["vector_lead"] < r["bonus_deficit"] for r in self.losses
            ),
            tied_at_cutoff=sum(r["cutoff_gap"] == 0 for r in self.losses),
            displaced_from=dict(
                sorted(Counter(r["rank_before"] for r in self.losses).items())
            ),
            displaced_to=dict(sorted(Counter(r["rank_after"] for r in self.losses).items())),
            medians={
                name: median(r[name] for r in self.losses)
                for name in (
                    "vector_lead",
                    "bonus_deficit",
                    "cutoff_gap",
                    "overlap_before",
                    "overlap_entrant",
                )
                if self.losses
            },
            losses=self.losses,
        )


def diagnose(root: Path, trial256: Path, trial128: Path, source: Path) -> dict[str, Any]:
    """Recompute all three searches and require exact agreement with the application."""
    labels = judgments(source, "test")
    queries = texts(source, "queries")
    docs = texts(source, "corpus")
    ids, passages = list(docs), list(docs.values())
    seen: set[str] = set()
    reports = {256: Diagnosis(), 128: Diagnosis()}
    with ExitStack() as stack:
        streams = [map(json.loads, stack.enter_context((root / "test.jsonl").open()))]
        for probes, trial in ((256, trial256), (128, trial128)):
            raw = trial / "raw"
            config = json.loads((raw / "runs.json").read_bytes())["configuration"]
            expected = dict(
                dataset_sha256=DIGEST,
                probes=probes,
                weight=WEIGHT,
                k=K,
                candidates=DEPTH,
                lists=LISTS,
            )
            if not expected.items() <= config.items():
                raise ValueError(f"expected the original {probes}-partition trial")
            for side in ("baseline", "challenger"):
                path = raw / f"{side}.jsonl"
                streams.append(map(json.loads, stack.enter_context(path.open())))
        exact = load_index(root, 0)
        ivf = load_index(root, 256)
        for row, base256, new256, base128, new128 in zip(*streams, strict=True):
            key = row["id"]
            if (
                key in seen
                or key not in labels
                or row["cutoff"] != 0
                or row["relevant"] != labels[key]
            ):
                raise ValueError(f"unexpected query or labels for {key}")
            seen.add(key)
            baseline = [ids[i] for i, _ in search(exact, row["vector"])]
            for recorded in (base256, base128):
                _verify(recorded, key, baseline, baseline[:K])
            for probes, logged in ((256, new256), (128, new128)):
                ivf.nprobe = probes
                pool = search(ivf, row["vector"])
                reports[probes].observe(
                    key,
                    set(labels[key]),
                    baseline[:K],
                    [ids[i] for i, _ in pool],
                    [score for _, score in pool],
                    overlap(queries[key], passages, pool),
                    logged,
                )
    if seen != labels.keys():
        raise ValueError("missing test queries")
    shared = reports[256].pairs() & reports[128].pairs()
    return dict(
        queries=len(seen),
        weight=WEIGHT,
        shared_displacements=len(shared),
        trials={str(p): report.summary() for p, report in reports.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="directory produced by examples.quora.prepare"
    )
    parser.add_argument("trial256", type=Path, help="original 256-partition trial directory")
    parser.add_argument("trial128", type=Path, help="original 128-partition trial directory")
    parser.add_argument("--cache", type=Path, default=Path(".replay-cache"))
    args = parser.parse_args()
    result = diagnose(args.root, args.trial256, args.trial128, dataset(args.cache))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
