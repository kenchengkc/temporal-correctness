"""Small deterministic checks that don't download data or load the ML framework."""

import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from numpy.typing import NDArray

from examples.quora import data, prepare
from examples.quora.develop import percentiles, quality
from examples.quora.search import K, overlap, search, select


def test_rerank_keeps_score_ties_and_handles_no_words() -> None:
    docs = ["!!!", "How does search work?", "WORK", "work"]
    pool = [(0, 0.9), (1, 0.89), (3, 0.8), (2, 0.8)]
    lexical = overlap("work work", docs, pool)
    assert lexical == [0, 0.25, 1, 1]
    assert select(pool, [], 0) == [0, 1, 3, 2]
    assert select(pool, lexical, 0.2) == [3, 2, 1, 0]
    assert overlap(".", docs, pool[:1]) == [0]
    assert select([(i, 1.0) for i in range(K + 1)], [], 0) == list(range(K))


def test_missing_faiss_neighbors_are_not_negative_indices() -> None:
    class Index:
        @staticmethod
        def search(
            matrix: NDArray[np.float32], depth: int
        ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
            assert matrix.shape == (1, 2) and matrix.dtype == np.float32
            return np.array([[0.1, -1.0]]), np.array([[2, -1]])

    assert search(Index(), [1.0, 2.0]) == [(2, 0.1)]


def test_rank_scores_use_all_labels_and_the_ideal_cutoff() -> None:
    relevant = {"a", "b"}
    r, m, n = quality(["x", "b"], relevant)
    assert (r, m) == (0.5, 0.5)
    assert n == pytest.approx(1 / (1 + math.log2(3)))
    keys = [str(i) for i in range(K)]
    assert quality(keys, {*keys, "extra"}) == (K / (K + 1), 1, 1)
    assert quality([], relevant) == (0, 0, 0)
    assert percentiles(list(range(20, 0, -1))) == {"p50": 10, "p95": 19, "p99": 20}


def test_published_settings_and_independent_scores() -> None:
    root = Path(data.__file__).parent
    sweep = list(map(json.loads, (root / "develop.jsonl").read_bytes().splitlines()))
    assert all(row["queries"] == 5000 for row in sweep)
    trials = [
        (ranking["ndcg"], row["probes"], ranking["weight"])
        for row in sweep
        for ranking in row["rankings"]
    ]
    assert len({(p, w) for _, p, w in trials}) == 40
    assert max(t for t in trials if t[1] > 0)[1:] == (256, 0.1)

    for filename in ("quality.json", "followup.json"):
        saved = json.loads((root / filename).read_bytes())
        metrics, audit = saved["comparison"]["metrics"], saved["audit"]
        assert audit["queries"] == metrics["judged_queries"] == 10_000
        for side in ("baseline", "challenger"):
            for score in ("recall", "mrr", "ndcg"):
                assert metrics[side][score] == pytest.approx(audit[side][score], abs=1e-13)
        assert audit["lost_labels"].items() <= metrics["lost_labels"].items()
        assert audit["change"]["ndcg"]["declined"] == metrics["regressions"]["ndcg"]


def test_length_bucketing_preserves_ids_and_single_query_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake(texts: list[str], cache: Path) -> list[list[float]]:
        return [[float(len(s))] * data.DIMENSION for s in texts]

    monkeypatch.setattr(prepare, "encode", fake)
    monkeypatch.setattr(prepare, "load_encoder", lambda _: lambda xs: fake(xs, tmp_path))
    corpus = {"3": "longest", "4": "x", "9": "aa"}
    vectors = prepare._corpus(corpus, tmp_path)
    assert vectors[:, 0].tolist() == [7, 1, 2]
    source = tmp_path / "test.zip"
    header = "query-id\tcorpus-id\tscore\n"
    with ZipFile(source, "w") as z:
        z.writestr(
            "quora/queries.jsonl", '{"_id":"q2","text":"é"}\n{"_id":"q1","text":"abc"}\n'
        )
        z.writestr("quora/qrels/dev.tsv", header + "q1\t3\t1\n")
        z.writestr("quora/qrels/test.tsv", header + "q2\t4\t1\nq2\t9\t1\n")
    prepare.build_rosters(tmp_path, source, tmp_path)
    row = json.loads((tmp_path / "test.jsonl").read_bytes())
    assert row == dict(
        id="q2", snapshot="test", cutoff=0, relevant=["4", "9"], vector=[1.0] * 384
    )


@pytest.mark.parametrize("body", ["a\tb\t0\n", "a\tb\t1\na\tb\t1\n"])
def test_reject_duplicate_or_graded_judgments(tmp_path: Path, body: str) -> None:
    source = tmp_path / "labels.zip"
    with ZipFile(source, "w") as z:
        z.writestr("quora/qrels/dev.tsv", "query-id\tcorpus-id\tscore\n" + body)
    with pytest.raises(ValueError, match="binary"):
        data.judgments(source, "dev")


def test_audit_rejects_mixed_trials_even_if_candidate_recall_matches(tmp_path: Path) -> None:
    from examples.quora.audit import audit, movements

    raw = tmp_path / "raw"
    raw.mkdir()
    pool = [{"id": str(i), "revision": 1} for i in range(50)]
    entry = dict(
        id="q",
        hits=pool[:K],
        candidates=pool,
        encode_ns=1,
        search_ns=1,
        select_ns=1,
        elapsed_ns=4,
    )
    for side in ("baseline", "challenger"):
        (raw / f"{side}.jsonl").write_text(json.dumps(entry))
    labels = {"q": ["0"]}
    metrics = dict(
        recall=1,
        reciprocal_rank=1,
        ndcg=1,
        candidate_recall=1,
        candidate_targets=[dict(id="0", rank=1)],
    )
    result = dict(observed=[dict(status="visible", **d) for d in pool[:K]], metrics=metrics)
    change = dict(id="q", eligible=["0"], baseline=result, challenger=result, lost_labels=[])
    path = tmp_path / "changes"
    path.write_text(json.dumps(change))
    assert audit(tmp_path, path, labels)["before_rerank"]["ndcg"] == 1
    unchanged: dict[str, list[str]] = {k: [] for k in movements(set(), set(), set())}
    path.write_text(json.dumps(change | {"reranking": unchanged}))
    assert audit(tmp_path, path, labels, paired=True)["movements"]["recovered"] == 0
    diagnosis = tmp_path / "prior.json"
    wrong_pair = {"query_id": "q", "doc_id": "1"}
    diagnosis.write_text(json.dumps({"trials": {"256": {"losses": [wrong_pair]}}}))
    with pytest.raises(ValueError, match="different displaced"):
        audit(tmp_path, path, labels, paired=True, diagnosis=diagnosis)

    path.write_text(json.dumps(change | {"lost_labels": ["0"]}))
    with pytest.raises(ValueError, match="lost labels"):
        audit(tmp_path, path, labels)
    path.write_text(json.dumps(change))
    pool[0], pool[K] = pool[K], pool[0]
    (raw / "challenger.jsonl").write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="candidate ranks"):
        audit(tmp_path, path, labels)
