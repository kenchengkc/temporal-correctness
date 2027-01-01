"""Serve each question through a warm encoder, Faiss and native MLflow tracing."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from functools import lru_cache
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

from examples.minilm import MODEL, REVISION, load_encoder

from . import stack
from .data import DIGEST, dataset, texts
from .rerank import Features, Policy, common_terms, coverage, density, rerank
from .search import DEPTH, LISTS, Candidate, K, load_index, overlap, search, select

# Torch and Faiss wheels can ship incompatible OpenMP runtimes. Load the index
# once in a separate process and include the round trip in every search time.
_model = lru_cache(maxsize=1)(load_encoder)


@lru_cache(maxsize=len(stack.FORUMS))
def _index(
    root: Path, probes: int, bounds: tuple[int, int] | None, guarded: bool, lock_index: bool
) -> Any:
    index = load_index(root, probes, bounds, reconstruct=guarded)
    if lock_index:
        from .resident import lock_buffers

        lock_buffers(index)
    return index


def _find(
    root: Path,
    probes: int,
    vector: list[float],
    bounds: tuple[int, int] | None,
    guarded: bool,
    lock_index: bool = False,
) -> tuple[list[Candidate], list[float]]:
    index = _index(root, probes, bounds, guarded, lock_index)
    pool = search(index, vector)
    # Faiss IDs are forum-local. Gather the exact float32 vectors before rebasing.
    means = density(index.reconstruct_batch([i for i, _ in pool])) if guarded else []
    if bounds is not None:
        pool = [(bounds[0] + i, score) for i, score in pool]
    return pool, means


def _encode(cache: Path, text: str) -> list[float]:
    return _model(cache)([text])[0]


@contextmanager
def encoder(cache: Path, inline: bool) -> Iterator[Callable[[str], list[float]]]:
    if inline:
        yield lambda text: _encode(cache, text)
        return
    # Keep the CPU model independent of the SDK's background export threads.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        yield lambda text: worker.submit(_encode, cache, text).result()


def serve(
    root: Path,
    cache: Path,
    roster: Path,
    probes: int,
    weight: float,
    *,
    challenger_first: bool,
    record_text: bool,
    flush_every: int,
    inline_encoder: bool,
    lock_index: bool = False,
    paired_rerank: bool = False,
    preserve_top_k: bool = False,
    dataset_name: str = "quora",
) -> None:
    # Only the serving process needs the SDK. The model and index workers spawn fresh.
    import mlflow
    from mlflow.entities import Document, SpanType
    from mlflow.environment_variables import (
        MLFLOW_ASYNC_TRACE_LOGGING_MAX_SPAN_BATCH_SIZE,
        MLFLOW_ASYNC_TRACE_LOGGING_MAX_WORKERS,
    )

    out = Path(os.environ["RETRIEVAL_OUTPUT"])
    policy = Policy()
    ranker = "reorder" if preserve_top_k else "guarded"
    by_forum = dataset_name == "cqadupstack"
    if by_forum:
        passages, queries, _ = stack.load(stack.dataset(cache))
    else:
        source = dataset(cache)
        passages = texts(source, "corpus")
        queries = texts(source, "queries")
    ids, docs = list(passages), list(passages.values())
    bounds = stack.ranges(ids) if by_forum else {}
    common = {f: common_terms(docs[a:b]) for f, (a, b) in bounds.items()}
    if paired_rerank and not by_forum:
        common[""] = common_terms(docs)
    if paired_rerank and len(np.load(root / "corpus.npy", mmap_mode="r")) != len(ids):
        raise ValueError("prepared matrix and dataset have different document counts")
    with roster.open(encoding="utf-8") as f:
        rows = list(map(json.loads, f))
    if not rows:
        raise ValueError("empty roster")

    def forum(key: str) -> str:
        return key.split(":", 1)[0] if by_forum else ""

    def documents(positions: list[int]) -> list[Document]:
        return [
            Document(
                id=ids[i],
                page_content=docs[i] if record_text else "",
                metadata={"revision": 1},
            )
            for i in positions
        ]

    def refs(positions: list[int]) -> list[dict[str, object]]:
        return [{"id": ids[i], "revision": 1} for i in positions]

    def request(
        row: dict[str, Any],
        worker: ProcessPoolExecutor,
        depth: int,
        alpha: float,
        guarded: bool,
    ) -> dict[str, Any]:
        key = row["id"]
        group = forum(key)
        text = queries[key]
        inputs = {"query_id": key, "cutoff": 0}
        start = perf_counter_ns()
        with mlflow.start_span("answer") as answer:
            answer.set_inputs(inputs)
            with mlflow.start_span("retrieve", span_type=SpanType.RETRIEVER) as final:
                final.set_inputs(inputs)
                t0 = perf_counter_ns()
                vector = embed(text)
                encode_ns = perf_counter_ns() - t0
                with mlflow.start_span("search", span_type=SpanType.RETRIEVER) as call:
                    call.set_inputs(inputs)
                    t1 = perf_counter_ns()
                    pool, means = worker.submit(
                        _find, root, depth, vector, bounds.get(group), guarded, lock_index
                    ).result()
                    search_ns = perf_counter_ns() - t1
                    positions = [i for i, _ in pool]
                    call.set_outputs(documents(positions))
                t2 = perf_counter_ns()
                if guarded:
                    signals = Features(coverage(text, docs, pool, common[group]), means)
                    hits = rerank(pool, signals, policy, preserve_top_k=preserve_top_k)
                else:
                    lexical = overlap(text, docs, pool) if alpha else []
                    hits = select(pool, lexical, alpha)
                select_ns = perf_counter_ns() - t2
                final.set_outputs(documents(hits))
            answer.set_outputs({"results": len(hits)})
        elapsed_ns = perf_counter_ns() - start
        if vector != row["vector"] or row["cutoff"] != 0:
            raise ValueError(f"request differs from reference for {key}")
        return dict(
            id=key,
            cutoff=0,
            elapsed_ns=elapsed_ns,
            trace_id=answer.trace_id,
            span_ids={span.name: span.span_id for span in (answer, final, call)},
            retrieve_ns=final.end_time_ns - final.start_time_ns,
            encode_ns=encode_ns,
            search_ns=search_ns,
            select_ns=select_ns,
            hits=refs(hits),
            candidates=refs(positions),
        )

    experiment = mlflow.set_experiment("beir-" + dataset_name)
    runs = {}
    flushes = {}
    configs = [("baseline", 0, 0.0), ("challenger", probes, weight)]
    if paired_rerank:
        configs = [("baseline", probes, weight), ("challenger", probes, 0.0)]
    if challenger_first:
        configs.reverse()
    for name, depth, alpha in configs:
        guarded = paired_rerank and name == "challenger"
        with (
            encoder(cache, inline_encoder) as embed,
            ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker,
        ):
            # Load every forum's index before requests are timed.
            warmed: set[str] = set()
            for position, warm in enumerate(rows):
                key = warm["id"]
                group = forum(key)
                if position < 25 or group not in warmed:
                    worker.submit(
                        _find,
                        root,
                        depth,
                        embed(queries[key]),
                        bounds.get(group),
                        guarded,
                        lock_index,
                    ).result()
                    warmed.add(group)
            with (
                (out / f"{name}.jsonl").open("x") as stream,
                mlflow.start_run(run_name=name) as run,
            ):
                runs[name] = run.info.run_id
                mlflow.log_params(
                    {
                        "nprobe": depth,
                        "ranker": ranker if guarded else "jaccard" if alpha else "dense",
                        **(asdict(policy) if guarded else {"lexical_weight": alpha}),
                        "record_text": record_text,
                        "inline_encoder": inline_encoder,
                        "lock_index": lock_index,
                        "flush_every": flush_every,
                    }
                )
                waits = []
                for n, row in enumerate(rows, 1):
                    record = request(row, worker, depth, alpha, guarded)
                    print(json.dumps(record, separators=(",", ":")), file=stream)
                    if n % flush_every == 0 or n == len(rows):
                        before = perf_counter_ns()
                        mlflow.flush_trace_async_logging()
                        waits.append(perf_counter_ns() - before)
                flushes[name] = {
                    "count": len(waits),
                    "total_ns": sum(waits),
                    "max_ns": max(waits),
                }
    manifest = {
        "experiment_id": experiment.experiment_id,
        "runs": runs,
        "flushes": flushes,
        "configuration": {
            "dataset": dataset_name,
            "policy": f"jaccard-vs-{ranker}" if paired_rerank else "dense-vs-jaccard",
            **(
                {
                    "guarded": asdict(policy),
                    "density_worker": "search",
                    "density_source": "faiss",
                }
                if paired_rerank
                else {}
            ),
            "dataset_sha256": stack.DIGEST if by_forum else DIGEST,
            "encoder": MODEL,
            "revision": REVISION,
            "python": platform.python_version(),
            "packages": {
                pkg: version(pkg) for pkg in ("faiss-cpu", "torch", "numpy", "transformers")
            },
            "mlflow": mlflow.__version__,
            "k": K,
            "candidates": DEPTH,
            "lists": 0 if by_forum else LISTS,
            "probes": probes,
            "weight": weight,
            "record_text": record_text,
            "flush_every": flush_every,
            "span_batch_size": MLFLOW_ASYNC_TRACE_LOGGING_MAX_SPAN_BATCH_SIZE.get(),
            "export_workers": MLFLOW_ASYNC_TRACE_LOGGING_MAX_WORKERS.get(),
            "inline_encoder": inline_encoder,
            "lock_index": lock_index,
            "order": list(runs),
        },
    }
    (out / "runs.json").write_text(json.dumps(manifest), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("roster", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".replay-cache"))
    parser.add_argument(
        "--dataset", dest="dataset_name", choices=("quora", "cqadupstack"), default="quora"
    )
    parser.add_argument("--probes", type=int, default=0)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--challenger-first", action="store_true")
    parser.add_argument(
        "--preserve-top-k",
        action="store_true",
        help="reorder only the original first ten candidates in the new ranker",
    )
    parser.add_argument(
        "--paired-rerank",
        action="store_true",
        help="compare Jaccard with guarded reranking on identical candidate searches",
    )
    parser.add_argument(
        "--lock-index",
        action="store_true",
        help="keep Faiss buffers in RAM until worker exit (requires sufficient mlock allowance)",
    )
    parser.add_argument(
        "--inline-encoder", action="store_true", help="share the SDK process with the model"
    )
    parser.add_argument(
        "--flush-every", type=int, default=100, help="requests between SDK flushes"
    )
    parser.add_argument(
        "--record-text", action="store_true", help="include public passage text in MLflow"
    )
    args = parser.parse_args()
    if args.preserve_top_k and not args.paired_rerank:
        parser.error("--preserve-top-k requires --paired-rerank")
    if args.dataset_name == "cqadupstack":
        if args.probes or not args.paired_rerank:
            parser.error("use --paired-rerank without --probes for exact per-forum search")
    elif not 1 <= args.probes <= LISTS:
        parser.error(f"choose 1 to {LISTS} probes for Quora")
    if not math.isfinite(args.weight) or args.weight < 0:
        parser.error("choose a finite nonnegative weight")
    # One export task per span plus a trace task in the pinned SDK's 1,000-task queue.
    if not 1 <= args.flush_every <= 250:
        parser.error("choose 1 to 250 requests per flush")
    if not os.environ.get("RETRIEVAL_OUTPUT") or not os.environ.get("MLFLOW_TRACKING_URI"):
        parser.error("run through bench.reads.live_study")
    serve(**vars(args))


if __name__ == "__main__":
    main()
