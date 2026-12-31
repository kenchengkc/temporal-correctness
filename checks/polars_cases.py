"""Compare generated histories against the Python scan and reduce the first wrong answer."""

import argparse
import json
import platform
import random
from dataclasses import asdict, replace
from itertools import product

import polars as pl

from checks.polars_asof import Engine, EntityType, polars_join
from checks.verify_polars import ENGINES
from temporal_correctness import Result, Revision, Timestamp, historical_join

VERSIONS = {"python": platform.python_version(), "polars": pl.__version__}


def _generate(seed: int) -> tuple[list[Revision], list[str], Timestamp]:
    rng = random.Random(seed)
    entities = ["ABC", "東京"]
    rng.shuffle(entities)
    a, b = entities
    cutoff = Timestamp(
        rng.choice((-10, 0, 10, 2**53 + 1)), rng.choice(("s", "ms", "us", "ns"))
    )

    def at(offset: int) -> Timestamp:
        return replace(cutoff, ticks=cutoff.ticks + offset)

    # The two spellings of é tie on time. Only the composed ID wins at the cutoff.
    rows = [
        Revision(a, "e\u0301", 1, cutoff, cutoff, None),
        Revision(a, "é", 1, cutoff, cutoff, 101),
        Revision(a, "é", 2, cutoff, at(1), 109),
        Revision(b, "é", 1, at(-1), at(-1), 202),
        Revision(b, "é", 2, at(-1), cutoff, deleted=True),
        Revision(b, "é", 3, at(-1), None, 303),
    ]
    for key in ("e\u0301", "Z", "Z\0", "東京"):
        event = at(rng.randint(-2, 1))
        for rev in rng.sample((0, 1, 2, 2**63, 2**64 - 1), rng.randint(1, 5)):
            available = rng.choice((None, at(-1), cutoff, at(1)))
            value = rng.choice((None, 0, 101, 2**70))
            rows.append(Revision(b, key, rev, event, available, value, rng.randrange(4) == 0))
    rows.append(rng.choice(rows))
    rng.shuffle(rows)
    return rows, entities, cutoff


def _check(seed: int, event_time_only: bool) -> int:
    rows, entities, cutoff = _generate(seed)
    dtypes: tuple[EntityType, ...] = (
        pl.String,
        pl.Enum(sorted(entities, reverse=bool(seed % 2))),
    )

    def compare(
        inputs: list[Revision], entity: str, dtype: EntityType, engine: Engine
    ) -> tuple[Result, Result]:
        expected = historical_join(inputs, entity, cutoff)
        if event_time_only:
            inputs = [replace(r, available_at=r.event_time) for r in inputs]
        actual = polars_join(
            inputs, entity, cutoff, query_dtype=dtype, history_dtype=dtype, engine=engine
        )
        return expected, actual

    for case in product(entities, dtypes, ENGINES):
        expected, actual = compare(rows, *case)
        if expected != actual:
            break
    else:
        return len(entities) * len(dtypes) * len(ENGINES)

    # Restart after each removal. Stop when no single row can be dropped.
    reduced = rows
    index = 0
    while index < len(reduced):
        subset = reduced[:index] + reduced[index + 1 :]
        if compare(subset, *case) == (expected, actual):
            reduced = subset
            index = 0
        else:
            index += 1

    entity, dtype, engine = case
    replay = f"python -m checks.polars_cases --seed {seed} --cases 1"
    report = dict(
        **VERSIONS,
        seed=seed,
        engine=engine,
        categories=dtype.categories.to_list() if isinstance(dtype, pl.Enum) else None,
        entity=entity,
        cutoff=asdict(cutoff),
        input_rows=len(rows),
        rows=[asdict(r) for r in reduced],
        expected=asdict(expected),
        actual=asdict(actual),
        replay=replay + (" --event-time-only" if event_time_only else ""),
    )
    print(json.dumps(report, ensure_ascii=False, default=sorted))
    raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="first seed")
    parser.add_argument("--cases", type=int, default=8, help="number of consecutive seeds")
    parser.add_argument(
        "--event-time-only",
        action="store_true",
        help="plant an availability leak in the Polars inputs",
    )
    args = parser.parse_args()
    if args.cases < 1 or args.seed < 0:
        parser.error("use a nonnegative seed and positive case count")
    comparisons = sum(
        _check(seed, args.event_time_only)
        for seed in range(args.seed, args.seed + args.cases)
    )
    summary = dict(**VERSIONS, seed=args.seed, cases=args.cases, comparisons=comparisons)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
