"""Can the previous release's search results predict which vectors to restore?"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from . import corpus

HERE = Path(__file__).parent
BUDGETS = (0, 5, 10, 15)
Panel = dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class Hits:
    minimum: int = 0
    expected: Fraction = Fraction()
    maximum: int = 0

    def __add__(self, other: Hits) -> Hits:
        return Hits(
            self.minimum + other.minimum,
            self.expected + other.expected,
            self.maximum + other.maximum,
        )


Scores = dict[str, Hits]


def plan(
    pending: set[str], history: Iterable[tuple[str, ...]], budget: int
) -> list[tuple[int, list[str]]]:
    """Return repair counts per tied group, including the zero bucket."""
    if not 0 <= budget <= len(pending):
        raise ValueError("budget outside the pending batch")
    counts = Counter(key for hits in history for key in hits)
    groups: dict[int, list[str]] = defaultdict(list)
    for key in pending:
        groups[counts[key]].append(key)
    result = []
    for score in sorted(groups, reverse=True):
        if budget == 0:
            break
        take = min(len(groups[score]), budget)
        result.append((take, groups[score]))
        budget -= take
    return result


def evaluate(
    pending: set[str],
    history: Iterable[tuple[str, ...]],
    test: Iterable[tuple[str, ...]],
    budget: int,
) -> Hits:
    """Freeze the plan, then compute exact expectations and extremes over tie breaks."""
    repairs = plan(pending, history, budget)
    counts = Counter(key for hits in test for key in hits)
    ready = sum(c for key, c in counts.items() if key not in pending)
    result = Hits(ready, Fraction(ready), ready)
    for take, group in repairs:
        gains = sorted(counts[key] for key in group)
        result += Hits(
            sum(gains[:take]),
            Fraction(take * sum(gains), len(group)),
            sum(gains[-take:]),
        )
    return result


def compare(
    previous: Panel,
    current: Panel,
    modules: dict[str, str],
    pending: set[str],
    budget: int,
) -> Scores:
    """Only hindsight may use current rankings to choose the repairs."""
    if previous.keys() != current.keys() or current.keys() != modules.keys():
        raise ValueError("question panel changed between releases")

    def held_out(groups: dict[str, str]) -> Hits:
        total = Hits()
        for label in set(groups.values()):
            train = (previous[q] for q in previous if groups[q] != label)
            test = (current[q] for q in current if groups[q] == label)
            total += evaluate(pending, train, test, budget)
        return total

    return {
        "Uniform": evaluate(pending, (), current.values(), budget),
        "Recurring": evaluate(pending, previous.values(), current.values(), budget),
        "Question out": held_out({q: q for q in current}),
        "Module out": held_out(modules),
        "Hindsight": evaluate(pending, current.values(), current.values(), budget),
    }


def queues(cache: Path | None) -> dict[str, list[str]]:
    """Keep the full candidate universe, including IDs absent from all rankings."""
    frozen: dict[str, list[str]] = json.loads((HERE / "queues.json").read_bytes())
    if cache is not None:
        rows = corpus.build(cache)
        rebuilt = {
            s.version: sorted(d.id for d in rows if d.revision == i and d.text is not None)
            for i, s in enumerate(corpus.sources(), 1)
            if i > 1
        }
        if rebuilt != frozen:
            raise ValueError("published queues differ from the source distributions")
    return frozen


def study(cache: Path | None = None) -> Iterator[tuple[str, int, dict[int, Scores]]]:
    """Score adjacent snapshots from the saved exact MiniLM rankings, offline."""
    with gzip.open(HERE / "report.json.gz") as stream:
        report = json.load(stream)
    prompts = json.loads((HERE / "questions.json").read_bytes())
    modules = {}
    for prompt in prompts:
        (target,) = prompt["relevant"]
        modules[prompt["id"]] = target.rsplit(".", 1)[0]
    batches = queues(cache)
    previous: Panel = {}
    revisions: dict[str, int] = {}
    for i, source in enumerate(corpus.sources(), 1):
        version = source.version
        batch = [] if i == 1 else batches[version]
        pending = set(batch)
        if len(pending) != len(batch):
            raise ValueError(f"duplicate pending ID in {version}")
        revisions.update(dict.fromkeys(pending, i))
        current: Panel = {}
        rows = (q for q in report["queries"] if q["snapshot"] == version)
        for row, prompt in zip(rows, prompts, strict=True):
            qid = prompt["id"]
            if (
                row["id"] != f"{qid}@{version}"
                or row["text"] != prompt["text"]
                or row["relevant"] != prompt["relevant"]
                or row["cutoff"] != str(source.available_at)
            ):
                raise ValueError(f"unexpected question at {version}")
            # Match (ID, revision) before reducing to stable IDs for prediction.
            for hit in row["as_of"]:
                if hit["status"] != "visible" or int(hit["revision"]) != revisions.get(
                    hit["id"], 1
                ):
                    raise ValueError(f"invalid reference at {version}: {hit['id']}")
            current[qid] = tuple(hit["id"] for hit in row["as_of"])
            if len(current[qid]) != 5 or len(set(current[qid])) != 5:
                raise ValueError(f"expected five distinct hits for {row['id']}")
        if previous:
            scores = {b: compare(previous, current, modules, pending, b) for b in BUDGETS}
            yield version, len(pending), scores
        previous = current


def tables(cache: Path | None = None) -> str:
    runs = list(study(cache))
    labels = list(runs[0][2][0])

    def row(name: str, values: Iterable[Hits]) -> str:
        return f"| {name} | " + " | ".join(f"{float(v.expected):.2f}" for v in values) + " |"

    heading = " | ".join(labels) + " |"
    result = [f"| Repairs | {heading}", "|" + " ---: |" * (1 + len(labels))]
    for b in BUDGETS:
        totals = [sum((scores[b][k] for _, _, scores in runs), Hits()) for k in labels]
        result.append(row(str(b), totals))
        if b == 15:
            result.append(
                "| Tie range at 15 | "
                + " | ".join(f"{v.minimum}–{v.maximum}" for v in totals)
                + " |"
            )
    result.extend(
        ["", f"| Release | Pending | {heading}", "| --- |" + " ---: |" * (1 + len(labels))]
    )
    for version, count, scores in runs:
        result.append(row(f"{version} | {count}", scores[15].values()))
    return "\n".join(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-sources",
        type=Path,
        metavar="CACHE",
        help="rebuild the queues from pinned source archives",
    )
    print(tables(parser.parse_args().verify_sources))
