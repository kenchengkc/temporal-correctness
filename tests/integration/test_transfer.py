"""Independent subset searches and regression checks for the offline transfer study."""

from fractions import Fraction
from itertools import combinations
from pathlib import Path

import pytest

from examples.sklearn_history import corpus, transfer
from examples.sklearn_history.transfer import Hits


def test_all_budget_optima_against_exhaustive_reranking() -> None:
    # Each row is the complete order of an independent toy index at k=3.
    # e never appears in history, z is irrelevant, and u,v,w are already ready.
    orders = ["cauezwbvd", "edcuwvbaz", "euvdcwabz", "dbwczauev"]
    pending = set("abcdez")
    current = [tuple(row[:3]) for row in orders]
    histories: list[list[tuple[str, ...]]] = [[], [("a", "b", "c"), ("a", "d", "u")], current]
    for history in histories:
        for budget in range(len(pending) + 1):
            scores: dict[int, list[int]] = {}
            for chosen in combinations(pending, budget):
                priority = sum(key in chosen for row in history for key in row)
                visible = set(chosen) | set("uvw")
                hits = 0
                for row in orders:
                    found = [key for key in row if key in visible][:3]
                    hits += len(set(found) & set(row[:3]))
                scores.setdefault(priority, []).append(hits)
            winners = scores[max(scores)]
            expected = Hits(min(winners), Fraction(sum(winners), len(winners)), max(winners))
            assert transfer.evaluate(pending, history, current, budget) == expected


def test_holding_out_siblings_and_the_current_release() -> None:
    previous: transfer.Panel = {"a": ("x",), "b": ("x",), "c": ("y",)}
    modules = {"a": "one", "b": "one", "c": "two"}
    current: transfer.Panel = dict.fromkeys(previous, ("y",))
    scores = transfer.compare(previous, current, modules, {"x", "y"}, 1)
    assert scores["Recurring"] == Hits()
    # a and b each see one x and one y. Withholding both leaves only y.
    assert scores["Question out"] == Hits(0, Fraction(1), 2)
    assert scores["Module out"] == Hits(2, Fraction(2), 2)
    assert scores["Hindsight"] == Hits(3, Fraction(3), 3)
    with pytest.raises(ValueError, match="question panel"):
        transfer.compare(previous, {}, modules, {"x", "y"}, 1)


def test_budget_must_be_feasible() -> None:
    for bad in (-1, 2):
        with pytest.raises(ValueError, match="budget"):
            transfer.plan({"x"}, (), bad)
    assert transfer.plan(set(), (), 0) == []


def test_wrong_revision_cannot_earn_credit(monkeypatch: pytest.MonkeyPatch) -> None:
    batches = transfer.queues(None)
    batches["1.7.2"].remove("sklearn.model_selection.TimeSeriesSplit")
    monkeypatch.setattr(transfer, "queues", lambda cache: batches)
    with pytest.raises(ValueError, match="invalid reference at 1.7.2"):
        list(transfer.study())


def test_rebuilt_batches_must_match(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(corpus, "build", lambda cache: [])
    with pytest.raises(ValueError, match="differ"):
        transfer.queues(tmp_path)


def test_published_curves() -> None:
    runs = list(transfer.study())
    assert [n for _, n, _ in runs] == [78, 98, 92, 49, 46, 52]
    for _, n, scores in runs:
        base = scores[0]["Uniform"].expected
        for budget, row in scores.items():
            assert row["Uniform"].expected == base + (150 - base) * budget / n
            assert row["Recurring"].maximum <= row["Hindsight"].expected
    # The delayed Faiss trace and same-panel backfill already cover 1.7.2.
    _, _, last = runs[-1]
    assert last[0]["Uniform"].expected == 115
    assert [s["Hindsight"].expected for s in last.values()] == [115, 130, 138, 143]
    assert transfer.tables() in (transfer.HERE / "TRANSFER.md").read_text(encoding="utf-8")
