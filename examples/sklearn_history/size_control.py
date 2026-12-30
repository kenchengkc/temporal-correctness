"""Control for the number of prior questions removed by a module holdout."""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from fractions import Fraction
from functools import cache, lru_cache
from math import comb

from . import corpus, transfer

BUDGET = 15


@lru_cache(maxsize=4)
def omissions(n: int, k: int) -> tuple[int, ...]:
    """One bit per k-subset. Row q marks the subsets containing q."""
    if not 1 <= k <= n:
        raise ValueError("invalid holdout size")

    @cache
    def masks(n: int, k: int) -> tuple[int, ...]:
        if k == 0:
            return (0,) * n
        if k == n:
            return (1,) * n
        # First list subsets containing the first item, then those omitting it.
        width = comb(n - 1, k - 1)
        yes = masks(n - 1, k - 1)
        no = masks(n - 1, k)
        return ((1 << width) - 1, *(a | (b << width) for a, b in zip(yes, no, strict=True)))

    result = masks(n, k)
    masks.cache_clear()
    return result


def histogram(rows: Iterable[int], full: int) -> list[int]:
    """Bucket j marks the columns with exactly j set bits across rows."""
    result = [full]
    for row in rows:
        result.append(0)
        for j in range(len(result) - 2, -1, -1):
            move = result[j] & row
            result[j] ^= move
            result[j + 1] |= move
    return result


def _group(
    previous: transfer.Panel,
    current: transfer.Panel,
    pending: set[str],
    sizes: dict[str, int],
    k: int,
    budget: int,
) -> Fraction:
    """Sum expected hits for questions belonging to modules of size k."""
    n = len(previous)
    full = (1 << comb(n, k)) - 1
    dropped = dict(zip(previous, omissions(n, k), strict=True))
    # At each bit position, scores[key][s] says whether the API appears
    # in exactly s retained rankings. Scores depend on the previous panel.
    scores = {
        key: histogram((full ^ dropped[q] for q, row in previous.items() if key in row), full)
        for key in pending
    }
    # Each test question contributes only in columns where it is absent from history.
    test = [(dropped[q], key) for q, row in current.items() if sizes[q] == k for key in row]
    ready = sum(key not in pending for _, key in test)
    gain = Fraction()
    # At each step, above[a] marks the columns where a candidates rank higher.
    above = [full]
    for s in range(max(map(len, scores.values())) - 1, -1, -1):
        # Each score histogram is a disjoint partition, so addition here is union.
        if s:
            at_least = histogram(
                (sum(levels[s:]) for levels in scores.values() if len(levels) > s), full
            )
        else:
            at_least = [0] * len(pending) + [full]
        targets = [
            mask & scores[key][s]
            for mask, key in test
            if key in pending and len(scores[key]) > s
        ]
        for eligible, columns in enumerate(at_least):
            if not columns:
                continue
            if eligible <= budget:
                gain += sum((m & columns).bit_count() for m in targets)
            else:
                # A target tied at the cutoff has (budget - better) places
                # among (eligible - better) candidates of equal priority.
                for better, mask in enumerate(above[:budget]):
                    tied = mask & columns
                    if tied:
                        count = sum((m & tied).bit_count() for m in targets)
                        gain += Fraction(count * (budget - better), eligible - better)
        above = at_least
    return ready + gain / comb(n - 1, k - 1)


def matched(
    previous: transfer.Panel,
    current: transfer.Panel,
    modules: dict[str, str],
    pending: set[str],
    budget: int,
) -> Fraction:
    """Omit the test question and average over k-1 other omissions for module size k."""
    if previous.keys() != current.keys() or previous.keys() != modules.keys():
        raise ValueError("question panel changed between releases")
    if not 0 <= budget <= len(pending):
        raise ValueError("budget outside the pending batch")
    if budget == len(pending):
        return Fraction(sum(map(len, current.values())))
    counts = Counter(modules.values())
    sizes = {q: counts[m] for q, m in modules.items()}
    return sum(
        (
            _group(previous, current, pending, sizes, k, budget)
            for k in sorted(set(sizes.values()))
        ),
        Fraction(),
    )


def table() -> str:
    """Reuse the transfer study's input checks, reference scores and queues."""
    with gzip.open(transfer.HERE / "report.json.gz") as stream:
        report = json.load(stream)
    panels: dict[str, transfer.Panel] = defaultdict(dict)
    modules = {}
    for row in report["queries"]:
        q, version = row["id"].rsplit("@", 1)
        panels[version][q] = tuple(hit["id"] for hit in row["as_of"])
        modules[q] = row["relevant"][0].rsplit(".", 1)[0]
    batches = transfer.queues(None)
    previous = panels[corpus.sources()[0].version]
    lines = [
        "| Release | Question out | Matched size | Module out | Matched minus module |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    totals = [Fraction()] * 4

    def render(label: str, values: list[Fraction]) -> str:
        return f"| {label} | " + " | ".join(f"{float(v):.2f}" for v in values) + " |"

    for version, _, scores in transfer.study():
        current = panels[version]
        control = matched(previous, current, modules, set(batches[version]), BUDGET)
        single = scores[BUDGET]["Question out"].expected
        module = scores[BUDGET]["Module out"].expected
        values = [single, control, module, control - module]
        lines.append(render(version, values))
        totals = [a + b for a, b in zip(totals, values, strict=True)]
        previous = current
    lines.append(render("Total", totals))
    return "\n".join(lines)


if __name__ == "__main__":
    print(table())
