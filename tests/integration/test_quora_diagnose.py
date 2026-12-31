"""Check the cutoff explanation independently of the large Quora indexes."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zipfile import ZipFile

import pytest

from examples.quora import diagnose
from examples.quora.data import DIGEST
from examples.quora.search import DEPTH, LISTS, K


def record(candidates: list[str], hits: list[str]) -> dict[str, Any]:
    return dict(
        id="q",
        cutoff=0,
        candidates=[dict(id=i, revision=1) for i in candidates],
        hits=[dict(id=i, revision=1) for i in hits],
    )


def test_stable_tie_and_search_losses_are_not_reranking_errors() -> None:
    pool = [str(i) for i in range(K + 2)]
    baseline = ["missing", pool[-1], *pool[: K - 2]]
    report = diagnose.Diagnosis()
    report.observe(
        "q",
        {"missing", "9", "11"},
        baseline,
        pool,
        [1.0] * K + [0.95, 0.9],
        [0.0] * K + [0.5, 1.0],
        record(pool, pool[:K]),
    )
    summary = report.summary()
    assert summary["missing_from_pool"] == summary["already_below_cutoff"] == 1
    assert summary["gained_over_exhaustive"] == 1
    assert summary["displaced"] == summary["promoted_by_reranking"] == 0
    assert summary["medians"] == {}


def test_replay_confirms_scores_and_rejects_order_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "tiny.zip"
    pool = [str(i) for i in range(DEPTH)]
    with ZipFile(source, "w") as archive:
        archive.writestr("quora/queries.jsonl", '{"_id":"q","text":"hello"}')
        archive.writestr(
            "quora/corpus.jsonl",
            "\n".join(
                json.dumps(dict(_id=key, text="hello" if key == "10" else "world"))
                for key in pool
            ),
        )
        archive.writestr(
            "quora/qrels/test.tsv", "query-id\tcorpus-id\tscore\nq\t9\t1\nq\t10\t1\n"
        )
    row = dict(id="q", cutoff=0, relevant=["9", "10"], vector=[1.0])
    (tmp_path / "test.jsonl").write_text(json.dumps(row))
    logs = [tmp_path / "d", tmp_path / "e"]
    for probes, trial in zip((256, 128), logs, strict=True):
        raw = trial / "raw"
        raw.mkdir(parents=True)
        config = dict(
            dataset_sha256=DIGEST,
            probes=probes,
            weight=0.1,
            k=K,
            candidates=DEPTH,
            lists=LISTS,
        )
        (raw / "runs.json").write_text(json.dumps(dict(configuration=config)))
        (raw / "baseline.jsonl").write_text(json.dumps(record(pool, pool[:K])))
        # Rank 11 wins rank 9. The new cutoff is the incumbent formerly at rank 9.
        hits = pool[:8] + ["10", "8"]
        (raw / "challenger.jsonl").write_text(json.dumps(record(pool, hits)))

    monkeypatch.setattr(diagnose, "load_index", lambda root, probes: SimpleNamespace())
    scores = [1.0] * 8 + [0.95, 0.9, 0.88] + [0.1] * (DEPTH - 11)
    monkeypatch.setattr(diagnose, "search", lambda index, vector: list(enumerate(scores)))
    result = diagnose.diagnose(tmp_path, logs[0], logs[1], source)
    assert result["shared_displacements"] == 1
    for summary in result["trials"].values():
        assert summary["displaced"] == summary["demoted_by_reranking"] == 1
        assert summary["bonus_overcame_lead"] == 1
        assert summary["tied_at_cutoff"] == 0
        assert summary["promoted_from"] == {11: 1}
        (loss,) = summary["losses"]
        assert (loss["doc_id"], loss["entrant_id"]) == ("9", "10")
        assert (loss["rank_before"], loss["rank_after"]) == (10, 11)
        assert loss["entrant_relevant"] is True
        assert loss["vector_lead"] == pytest.approx(0.02)
        assert loss["bonus_deficit"] == pytest.approx(0.1)
        assert loss["cutoff_gap"] == pytest.approx(0.05)

    path = logs[1] / "raw" / "challenger.jsonl"
    path.write_text(json.dumps(record(pool, pool[:K])))
    with pytest.raises(ValueError, match="hits differ"):
        diagnose.diagnose(tmp_path, logs[0], logs[1], source)
    pool[-2], pool[-1] = pool[-1], pool[-2]
    path.write_text(json.dumps(record(pool, hits)))
    with pytest.raises(ValueError, match="candidates differ"):
        diagnose.diagnose(tmp_path, logs[0], logs[1], source)
