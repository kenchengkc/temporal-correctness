"""Check the active Polars build against the correction fixture and reversed Enums."""

from itertools import product

import polars as pl

from checks.polars_asof import Engine, EntityType, polars_join
from replay import CASES, CORRECTION, at, clock
from temporal_correctness import historical_join

ENTITIES = ("ABC", "XYZ")
ENGINES: tuple[Engine, ...] = ("in-memory", "streaming")


def check_compatible(engine: Engine) -> bool:
    dtypes: tuple[EntityType, ...] = (
        pl.String,
        pl.Enum(ENTITIES),
        pl.Enum(ENTITIES[::-1]),
    )
    passed = total = 0
    for dtype, entity, (minute, _) in product(dtypes, ENTITIES, CASES):
        cutoff = at(minute)
        expected = historical_join(CORRECTION, entity, cutoff)
        actual = polars_join(
            CORRECTION,
            entity,
            cutoff,
            query_dtype=dtype,
            history_dtype=dtype,
            engine=engine,
        )
        total += 1
        if actual == expected:
            passed += 1
        else:
            print(
                f"FAIL {engine} {dtype} {entity} {clock(cutoff)} UTC  expected {expected}  got {actual}"
            )

    print(f"{engine}  {passed}/{total} compatible joins agreed with Python")
    return passed == total


def check_reversed(engine: Engine) -> bool:
    rejected = 0
    for entity in ENTITIES:
        try:
            actual = polars_join(
                CORRECTION,
                entity,
                at(5),
                query_dtype=pl.Enum(ENTITIES),
                history_dtype=pl.Enum(ENTITIES[::-1]),
                engine=engine,
            )
        except pl.exceptions.SchemaError as error:
            if "Enum categories must match" not in str(error):
                raise
            rejected += 1
        else:
            print(
                f"FAIL {engine} {entity} 16:05 UTC  expected Enum SchemaError  got {actual.match}"
            )

    print(f"{engine}  {rejected}/{len(ENTITIES)} reversed Enums rejected with SchemaError")
    return rejected == len(ENTITIES)


if __name__ == "__main__":
    print(f"Polars {pl.__version__} from {pl.__file__}")
    results = [
        check(engine) for engine in ENGINES for check in (check_compatible, check_reversed)
    ]
    raise SystemExit(0 if all(results) else 1)
