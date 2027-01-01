"""Bound nDCG changes and challenger p95 when retrieval logs omit whole calls.

Use a complete, independent query file. A recorded empty ranking counts as
a miss. An absent query may have any score in [0, 1] and any nonnegative
duration. Use revision-compare on complete runs for rollout checks.
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from dataclasses import dataclass
from decimal import Decimal
from itertools import chain
from pathlib import Path

from ._cli import INPUT_ERRORS
from ._replay_io import add_inputs, load_run, open_panel, publish, stage_outputs
from ._stages import _ReadyTimes
from .compare import Side, _side
from .replay import Result, Run, _attach_run, _Catalog, _check_coverage, _references


@dataclass
class _Ndcg:
    judged: int = 0
    paired: int = 0
    paired_sum: Decimal = Decimal(0)
    lower: Decimal = Decimal(0)
    upper: Decimal = Decimal(0)

    def add(self, baseline: float | None, challenger: float | None) -> None:
        """Keep one-sided scores. Only the missing side varies from zero to one."""
        self.judged += 1
        left = Decimal(str(baseline)) if baseline is not None else Decimal(0)
        right = Decimal(str(challenger)) if challenger is not None else Decimal(0)
        delta = right - left
        self.lower += delta
        self.upper += delta
        if baseline is None:
            self.lower -= 1
        if challenger is None:
            self.upper += 1
        if baseline is not None and challenger is not None:
            self.paired += 1
            self.paired_sum += delta

    def summary(self) -> dict[str, float | str | None]:
        winner = "unknown"
        if self.lower > 0:
            winner = "challenger"
        elif self.upper < 0:
            winner = "baseline"
        elif self.judged and self.lower == self.upper == 0:
            winner = "tie"
        return dict(
            paired_queries=self.paired,
            observed=float(self.paired_sum / self.paired) if self.paired else None,
            lower=float(self.lower / self.judged) if self.judged else None,
            upper=float(self.upper / self.judged) if self.judged else None,
            winner=winner,
        )


def _p95(times: list[int], total: int) -> dict[str, int | None]:
    """Place missing clocks first or last in the full nearest-rank ordering."""
    times.sort()
    n = len(times)
    # Zero-based index of ceil(0.95 * total), just as in revision-compare.
    index = (95 * total - 1) // 100
    missing = total - n
    return dict(
        queries=n,
        observed=times[(95 * n - 1) // 100] if n else None,
        lower=times[index - missing] if index >= missing else 0,
        upper=times[index] if index < n else None,
    )


def _observe(
    row: Result,
    catalog: _Catalog,
    ready: _ReadyTimes | None,
    run: Run,
    candidates: Run | None,
    k: int,
) -> Side | None:
    key = row["id"]
    call = run.get(key)
    if call is None:
        return None
    # Keep the two runs' hits and clocks separate, even when one is absent.
    result = row.copy()
    pool = _attach_run(result, catalog, ready, {key: call}, candidates, k)
    for hit in chain(result["observed"], pool or ()):
        if hit["status"] != "visible":
            raise ValueError(f"{hit['status']} revision {hit['id']!r} for query {key!r}")
    return _side(result, pool, k, metrics=True)


def _run(args: argparse.Namespace) -> dict[str, object]:
    scores = _Ndcg()
    times = []
    total = left = right = paired = 0
    with ExitStack() as resources:
        staged = stage_outputs(resources, args.missing_jsonl)
        gaps = None
        if args.missing_jsonl:
            gaps = resources.enter_context(
                staged[args.missing_jsonl].open("x", encoding="utf-8")
            )
        index, queries, readiness = open_panel(resources, args)

        def load(path: Path) -> tuple[Run, Run | None]:
            return load_run(
                resources, path, None, args.retriever, args.candidate_span, allow_empty=True
            )

        baseline, challenger = load(args.baseline), load(args.challenger)
        for row, catalog, ready in _references(
            index, queries, args.k, args.batch_size, readiness, mode="judged"
        ):
            sides = []
            for name, run in (("baseline", baseline), ("challenger", challenger)):
                try:
                    sides.append(_observe(row, catalog, ready, *run, args.k))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{name}: {exc}") from exc
            before, after = sides
            total += 1
            left += before is not None
            right += after is not None
            paired += before is not None and after is not None
            if gaps and (before is None or after is None):
                missing = []
                if before is None:
                    missing.append("baseline")
                if after is None:
                    missing.append("challenger")
                gap = dict(id=row["id"], cutoff=row["cutoff"], missing=missing)
                print(json.dumps(gap), file=gaps)
            if after is not None and "span" in after:
                times.append(int(after["span"]["duration_ns"]))
            if row["eligible"]:
                scores.add(
                    before["metrics"]["ndcg"] if before is not None else None,
                    after["metrics"]["ndcg"] if after is not None else None,
                )
        for name, count, run in (
            ("baseline", left, baseline),
            ("challenger", right, challenger),
        ):
            try:
                _check_coverage(count, *run)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
        if gaps:
            gaps.close()
            publish(staged)
    return dict(
        k=args.k,
        queries=total,
        judged_queries=scores.judged,
        observed=dict(baseline=left, challenger=right, paired=paired),
        ndcg_delta=scores.summary(),
        challenger_p95_ns=_p95(times, total),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_inputs(parser)
    parser.add_argument("--baseline", type=Path, required=True, help="current run JSONL")
    parser.add_argument("--challenger", type=Path, required=True, help="proposed run JSONL")
    parser.add_argument(
        "--missing-jsonl",
        type=Path,
        help="write missing sides by query ID and cutoff to a new file",
    )
    args = parser.parse_args()
    if args.verify and not args.archive:
        parser.error("--verify requires --archive")
    if args.candidate_span is not None and not args.retriever:
        parser.error("--candidate-span requires --retriever")
    try:
        print(json.dumps(_run(args), sort_keys=True))
    except INPUT_ERRORS as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
