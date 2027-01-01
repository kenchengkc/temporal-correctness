"""Regression checks for fixed-pool ranking, forum isolation and label accounting."""

import json
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from examples.quora import stack
from examples.quora.audit import movements
from examples.quora.rerank import Features, Policy, common_terms, coverage, density, rerank
from examples.quora.search import K, overlap, select

STUDY = Path(__file__).resolve().parents[2] / "examples/quora"


def test_live_policy_matches_the_development_selection_rule() -> None:
    sweep = json.loads((STUDY / "tune.json").read_bytes())
    old = sweep["jaccard"]
    eligible = [
        r
        for r in sweep["grid"]
        if 10 * r["drops"] <= old["drops"] and r["recall"] >= old["recall"]
    ]
    winner = max(eligible, key=lambda r: r["ndcg"])
    assert asdict(Policy()).items() <= winner.items()


def test_recovery_tracks_the_same_pairs_at_both_search_depths() -> None:
    trials = json.loads((STUDY / "diagnosis.json").read_bytes())["trials"]
    audits = json.loads((STUDY / "rerank-quality.json").read_bytes())["quora"]
    for policy, recovered in [("guarded", 89), ("reorder", 105)]:
        audit = audits[f"jaccard-vs-{policy}"]
        ranks = {(r["query_id"], r["doc_id"]): r["rank"] for r in audit["new_ranks"]}
        assert len(ranks) == len(audit["new_ranks"]) == 105
        assert len({q for q, _ in ranks}) == 97
        for probes in ("256", "128"):
            losses = trials[probes]["losses"]
            assert ranks.keys() == {(r["query_id"], r["doc_id"]) for r in losses}
            assert all(r["rank_before"] <= K < r["rank_after"] for r in losses)
        found = [rank for rank in ranks.values() if rank is not None]
        assert len(found) == audit["movements"]["recovered"] == recovered
        assert all(1 <= rank <= K for rank in found)


def test_margin_prevents_a_single_shared_word_from_stealing_the_last_slot() -> None:
    # This document's extra detail hurts Jaccard even though it covers the query.
    docs = ["recover files from a backup"] * K + ["recover files"]
    pool = [(i, 0.8) for i in range(K)] + [(K, 0.79)]
    query = "recover files"
    assert K in select(pool, overlap(query, docs, pool), 0.1)
    vectors = np.eye(K + 1, dtype=np.float32)
    signals = Features(coverage(query, docs, pool, set()), density(vectors))
    assert signals.coverage == [0.4] * (K + 1)
    assert rerank(pool, signals) == list(range(K))
    docs[K - 1] = "restore files"
    signals = Features(coverage(query, docs, pool, set()), density(vectors))
    assert K in rerank(pool, signals, Policy(margin=0))
    assert K not in rerank(pool, signals)
    docs[K - 1] = "restore documents"
    signals = Features(coverage(query, docs, pool, set()), density(vectors))
    assert K not in rerank(pool, signals)  # Exactly at the margin, keep the earlier hit.
    pool[-1] = (K, 0.795)
    assert K in rerank(pool, signals)
    assert K not in rerank(pool, signals, preserve_top_k=True)


@pytest.mark.parametrize("depth", [0, 1, 9, 10, 11, 50])
def test_reorder_only_preserves_the_entire_candidate_prefix(depth: int) -> None:
    random = np.random.default_rng(depth)
    for _ in range(100):
        pool = [(int(i), 0.9) for i in random.permutation(depth)]
        signals = Features(random.random(depth).tolist(), random.random(depth).tolist())
        reordered = rerank(pool, signals, preserve_top_k=True)
        assert sorted(reordered) == sorted(i for i, _ in pool[:K])
        # Every original candidate appearing in both outputs has the same relative rank.
        common = set(rerank(pool, signals)) & set(reordered)
        assert [i for i in reordered if i in common] == [
            i for i in rerank(pool, signals) if i in common
        ]


def test_common_terms_count_titles_not_occurrences() -> None:
    docs = ["the THE", "the rare rare"] + [""] * 38
    assert common_terms(docs) == {"the"}
    assert coverage("THE", docs, [(0, 0.9)], {"the"}) == [0.0]
    assert density(np.ones((1, 1), dtype=np.float32)) == [0.0]
    assert density(np.empty((0, 1), dtype=np.float32)) == []
    assert rerank([], Features([], [])) == []
    with pytest.raises(ValueError, match="shorter"):
        rerank([(0, 0.2)], Features([0], []))


def test_density_matches_pairwise_cosines_and_ties_are_stable() -> None:
    matrix = np.random.default_rng(0).standard_normal((70, 32), dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    pool = [(i, 0.85) for i in range(69, 19, -1)]
    group = matrix[[i for i, _ in pool]]
    signals = Features(coverage("!", [""] * len(matrix), pool, set()), density(group))
    v = group.astype(np.float64)
    dots = v @ v.T
    np.fill_diagonal(dots, 0)
    np.testing.assert_allclose(signals.density, dots.sum(axis=1) / 49, atol=1e-7)
    assert rerank(pool, signals, Policy(0, 0, 0)) == [i for i, _ in pool[:K]]


def test_recovery_does_not_hide_fresh_losses_or_abandoned_promotions() -> None:
    totals: Counter[str] = Counter()
    for dense, old, new in product((set(), {"d"}), repeat=3):
        row = movements(dense, old, new)
        assert dense - old == row["recovered"] | row["still_dropped"]
        assert dense - new == row["newly_dropped"] | row["still_dropped"]
        assert old - new == row["newly_dropped"] | row["lost_promotions"]
        assert new - old == row["recovered"] | row["new_promotions"]
        totals.update({key: len(ids) for key, ids in row.items()})
    assert set(totals.values()) == {1}


def test_forum_ranges_are_contiguous() -> None:
    ids = ["android:1", "android:2", "gaming:1"]
    assert stack.ranges(ids) == {"android": (0, 2), "gaming": (2, 3)}
    with pytest.raises(ValueError, match="contiguous"):
        stack.ranges(ids + ["android:4"])
