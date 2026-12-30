"""Cross-check packed omission masks against direct subset enumeration."""

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb

import pytest

from examples.sklearn_history import size_control, transfer


def test_masks_are_lexicographic_combinations() -> None:
    for n in range(1, 8):
        for k in range(1, n + 1):
            masks = size_control.omissions(n, k)
            assert all(m.bit_count() == comb(n - 1, k - 1) for m in masks)
            for bit, subset in enumerate(combinations(range(n), k)):
                assert tuple(i for i, m in enumerate(masks) if m & (1 << bit)) == subset


def exhaustive(
    previous: transfer.Panel,
    current: transfer.Panel,
    modules: dict[str, str],
    pending: set[str],
    budget: int,
) -> Fraction:
    """Try every matched deletion and every equal-budget repair subset."""
    result = Fraction()
    for q, test in current.items():
        k = list(modules.values()).count(modules[q])
        trials = []
        for omitted in combinations(previous.keys() - {q}, k - 1):
            train = Counter(
                key
                for other, row in previous.items()
                if other != q and other not in omitted
                for key in row
            )
            options: dict[int, list[int]] = {}
            for chosen in combinations(pending, budget):
                priority = sum(train[key] for key in chosen)
                value = sum(key not in pending or key in chosen for key in test)
                options.setdefault(priority, []).append(value)
            winners = options[max(options)]
            trials.append(Fraction(sum(winners), len(winners)))
        result += sum(trials, Fraction()) / len(trials)
    return result


def test_every_matched_removal_and_repair_against_brute_force() -> None:
    # Six questions across modules of sizes 1, 2, 3. r is ready, e is new.
    previous = {
        q: tuple(row)
        for q, row in zip("123456", ["ab", "ac", "br", "cr", "cd", "ar"], strict=True)
    }
    current = {
        q: tuple(row)
        for q, row in zip("654321", ["ae", "bd", "be", "cr", "dc", "dr"], strict=True)
    }
    pending = set("abcde")
    for labels in ("abbccc", "aaaaaa", "abcdef"):
        modules = dict(zip("123456", labels, strict=True))
        for budget in range(6):
            expected = exhaustive(previous, current, modules, pending, budget)
            assert (
                size_control.matched(previous, current, modules, pending, budget) == expected
            )


def test_malformed_inputs() -> None:
    with pytest.raises(ValueError, match="holdout size"):
        size_control.omissions(5, 0)
    with pytest.raises(ValueError, match="panel"):
        size_control.matched({}, {}, {"q": "a"}, set(), 0)
    with pytest.raises(ValueError, match="budget"):
        size_control.matched({}, {}, {}, set(), 1)


def test_published_size_control() -> None:
    assert size_control.table() in (transfer.HERE / "SIZE_CONTROL.md").read_text(
        encoding="utf-8"
    )
