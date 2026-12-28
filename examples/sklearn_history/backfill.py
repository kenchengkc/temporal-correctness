"""Measure the effect of restoring a delayed batch on the last release."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import faiss
from revision_index.replay import Query, Readiness, Reference, replay, summarize
from revision_index.retrieval import Document, VectorIndex

from examples.minilm import write_jsonl

from .faiss_run import Row, _matrix, _read, _snapshot


def _search(
    live: list[Row], questions: list[Row], probes: int = 0
) -> dict[str, list[Reference]]:
    """Rebuild Faiss from scratch. Zero probes selects the exhaustive control."""
    vectors = _matrix(live)
    index = faiss.IndexFlatIP(vectors.shape[1])
    if probes:
        index = faiss.IndexIVFFlat(index, vectors.shape[1], 8, faiss.METRIC_INNER_PRODUCT)
        index.train(vectors)
        index.nprobe = probes
    index.add(vectors)
    _, labels = index.search(_matrix(questions), 5)
    if (labels < 0).any():
        raise RuntimeError("Faiss returned fewer than five hits")
    return {
        q["id"]: [Reference(live[i]["id"], live[i]["revision"]) for i in group]
        for q, group in zip(questions, labels, strict=True)
    }


def study(data: Path, output: Path) -> None:
    faiss.omp_set_num_threads(1)
    docs = _read(data / "documents.jsonl")
    last = max(d["available_at"] for d in docs)
    questions = [q for q in _read(data / "queries.jsonl") if q["cutoff"] == last]
    queries = [Query(**q) for q in questions]
    index = VectorIndex((Document(**d) for d in docs), dimension=384)
    live = _snapshot(docs, last)
    pending = {d["id"] for d in live if d["available_at"] == last}
    ready = [
        Readiness(
            d["id"], d["revision"], None if d["available_at"] == last else d["available_at"]
        )
        for d in docs
        if d["vector"] is not None
    ]

    def restore(ids: Sequence[str]) -> list[Row]:
        missing = pending.difference(ids)
        return [d for d in live if d["id"] not in missing]

    observed = _search(restore([]), questions)
    report = replay(index, queries, readiness=ready, observed=observed)
    baseline = summarize(report)
    if baseline["searchable_overlap"] != baseline["searchable_hits"]:
        raise RuntimeError("flat search disagrees with the searchable reference")
    exact = {
        q["id"]: {Reference(h["id"], int(h["revision"])) for h in q["as_of"]}
        for q in report["queries"]
    }

    def score(ids: list[str], sample: list[Row]) -> int:
        run = _search(restore(ids), sample)
        return sum(len(exact[key].intersection(hits)) for key, hits in run.items())

    # Verify the entire predicted curve with an independent flat index.
    order = [r["id"] for r in report["backfill"]]
    predicted = [baseline["ready_hits"]] + [r["ceiling_hits"] for r in report["backfill"]]
    measured = [score(order[:n], questions) for n in range(len(order) + 1)]
    if predicted != measured:
        raise RuntimeError(f"Faiss differs from exact ceilings: {measured} vs {predicted}")

    # Hold out each question once. The plan sees only the other 29.
    budgets = (0, 5, 10, 15)
    test = dict.fromkeys(budgets, 0)
    for i, question in enumerate(questions):
        train = queries[:i] + queries[i + 1 :]
        plan = replay(index, train, readiness=ready)["backfill"]
        if len(plan) < max(budgets):
            raise RuntimeError("insufficient training targets for the requested budgets")
        for n in budgets:
            test[n] += score([r["id"] for r in plan[:n]], [question])

    print(f"{len(pending)} delayed vectors, {baseline['as_of_hits']} exact targets")
    print("restored   same queries   held out   uniform random (expected)")
    for n in budgets:
        expected = baseline["ready_hits"] + baseline["pending_hits"] * n / len(pending)
        print(f"{n:8} {measured[n]:14} {test[n]:10} {expected:27.2f}")
    print(f"All {len(order)} ranked repairs: {measured[-1]} hits")

    print("IVF probes   pending   missed   published   searchable")
    for probes in (1, 2, 4, 8):
        run = _search(restore([]), questions, probes)
        stats = summarize(replay(index, queries, readiness=ready, observed=run))
        print(
            f"{probes:10} {stats['pending_hits']:9} {stats['missed_hits']:8} "
            f"{stats['observed_overlap']:11} {stats['searchable_overlap']:12}"
        )

    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "ready.jsonl", (asdict(r) for r in ready))
    write_jsonl(output / "queries.jsonl", questions)
    write_jsonl(
        output / "run.jsonl",
        ({"id": key, "hits": [asdict(h) for h in hits]} for key, hits in observed.items()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path, help="new directory for release traces")
    args = parser.parse_args()
    study(args.data, args.output)
