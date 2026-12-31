"""How much can a partial trace export tell us about published recall@5?

The query panel and its exact published targets are known. Missing calls may
return anything from an empty list to every target, regardless of embedding
readiness. These are logical bounds, with no assumption of random trace loss.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from revision_index.mlflow import open_run
from revision_index.replay import Evidence, Reference, Result

from .report import load_report

Call = tuple[str, int, tuple[Reference, ...]]


@dataclass
class Coverage:
    queries: int = 0
    covered: int = 0
    targets: int = 0
    covered_targets: int = 0
    hits: int = 0

    @property
    def max_hits(self) -> int:
        return self.hits + self.targets - self.covered_targets


def _refs(hits: list[Evidence]) -> tuple[Reference, ...]:
    return tuple(Reference(h["id"], int(h["revision"])) for h in hits)


def measure(
    queries: list[Result], calls: Iterable[Call], k: int
) -> dict[str | None, Coverage]:
    """Score only supplied calls. Empty outputs count as observed misses."""
    panel = {q["id"]: q for q in queries}
    if not panel or len(panel) != len(queries):
        raise ValueError("empty panel or duplicate query ID")
    observed = {}
    for key, cutoff, hits in calls:
        if key not in panel or key in observed:
            raise ValueError(f"unexpected or duplicate query ID {key!r}")
        if int(panel[key]["cutoff"]) != cutoff:
            raise ValueError(f"cutoff mismatch for {key!r}")
        if len(hits) > k or len(set(hits)) != len(hits):
            raise ValueError(f"excessive or duplicate hits for {key!r}")
        observed[key] = hits

    counts: dict[str | None, Coverage] = defaultdict(Coverage)
    total = Coverage()
    for key, q in panel.items():
        targets = set(_refs(q["as_of"]))
        if len(targets) != len(q["as_of"]) or len(targets) != min(k, q["visible"]):
            raise ValueError(f"invalid published targets for {key!r}")
        returned = observed.get(key)
        overlap = len(targets.intersection(returned)) if returned else 0
        for group in (counts[q["snapshot"]], total):
            group.queries += 1
            group.targets += len(targets)
            if returned is not None:
                group.covered += 1
                group.covered_targets += len(targets)
                group.hits += overlap
    counts[None] = total
    return dict(counts)


def table(label: str, counts: dict[str | None, Coverage]) -> None:
    def ratio(hits: int, total: int) -> str:
        return f"{hits}/{total}" if total else "—"

    print(label)
    print()
    print("| Release | Calls covered | Covered recall | Minimum recall | Maximum recall |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for name, c in counts.items():
        print(
            f"| {name if name is not None else 'All'} | {c.covered}/{c.queries} | "
            f"{ratio(c.hits, c.covered_targets)} | {ratio(c.hits, c.targets)} | "
            f"{ratio(c.max_hits, c.targets)} |"
        )
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlflow", type=Path, help="score a subset of the saved query panel")
    parser.add_argument("--retriever", help="MLflow retriever span name")
    args = parser.parse_args()
    if bool(args.mlflow) != bool(args.retriever):
        parser.error("use --mlflow and --retriever together")
    report = load_report()
    rows, k = report["queries"], report["k"]
    if args.mlflow:
        try:
            with open_run(args.mlflow, retriever=args.retriever) as run:
                calls = ((s.query_id, s.cutoff, s.hits) for s in run.observed.values())
                table("MLflow export", measure(rows, calls, k))
        except (OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
    else:
        full = [(q["id"], int(q["cutoff"]), _refs(q["observed"])) for q in rows]
        last = max(int(q["cutoff"]) for q in rows)
        subset = [
            call
            for q, call in zip(rows, full, strict=True)
            if call[1] != last or set(_refs(q["as_of"])).issubset(call[2])
        ]
        table("Complete Faiss run", measure(rows, full, k))
        table(
            "Deliberately hiding every final-release query with a miss",
            measure(rows, subset, k),
        )
