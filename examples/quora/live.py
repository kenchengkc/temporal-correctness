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
from functools import lru_cache
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import mlflow
from mlflow.entities import Document, SpanType

from examples.minilm import MODEL, REVISION, load_encoder

from .data import DIGEST, dataset, texts
from .search import DEPTH, LISTS, Candidate, K, load_index, overlap, search, select

# Torch and Faiss wheels can ship incompatible OpenMP runtimes. Load the index
# once in a separate process and include the round trip in every search time.
_index = lru_cache(maxsize=1)(load_index)
_model = lru_cache(maxsize=1)(load_encoder)


def _find(root: Path, probes: int, vector: list[float]) -> list[Candidate]:
    return search(_index(root, probes), vector)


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
) -> None:
    out = Path(os.environ["RETRIEVAL_OUTPUT"])
    source = dataset(cache)
    passages = texts(source, "corpus")
    ids, docs = list(passages), list(passages.values())
    queries = texts(source, "queries")
    with roster.open(encoding="utf-8") as f:
        rows = list(map(json.loads, f))
    if not rows:
        raise ValueError("empty roster")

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
        row: dict[str, Any], worker: ProcessPoolExecutor, depth: int, alpha: float
    ) -> dict[str, Any]:
        key = row["id"]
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
                    pool = worker.submit(_find, root, depth, vector).result()
                    search_ns = perf_counter_ns() - t1
                    positions = [i for i, _ in pool]
                    call.set_outputs(documents(positions))
                t2 = perf_counter_ns()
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
            encode_ns=encode_ns,
            search_ns=search_ns,
            select_ns=select_ns,
            hits=refs(hits),
            candidates=refs(positions),
        )

    experiment = mlflow.set_experiment("beir-quora")
    runs = {}
    flushes = {}
    configs = [("baseline", 0, 0.0), ("challenger", probes, weight)]
    if challenger_first:
        configs.reverse()
    for name, depth, alpha in configs:
        with (
            encoder(cache, inline_encoder) as embed,
            ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker,
        ):
            for warm in rows[:25]:
                vector = embed(queries[warm["id"]])
                worker.submit(_find, root, depth, vector).result()
            with (
                (out / f"{name}.jsonl").open("x") as stream,
                mlflow.start_run(run_name=name) as run,
            ):
                runs[name] = run.info.run_id
                mlflow.log_params(
                    {
                        "nprobe": depth,
                        "lexical_weight": alpha,
                        "record_text": record_text,
                        "inline_encoder": inline_encoder,
                        "flush_every": flush_every,
                    }
                )
                waits = []
                for n, row in enumerate(rows, 1):
                    record = request(row, worker, depth, alpha)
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
            "dataset_sha256": DIGEST,
            "encoder": MODEL,
            "revision": REVISION,
            "python": platform.python_version(),
            "packages": {
                pkg: version(pkg) for pkg in ("faiss-cpu", "torch", "numpy", "transformers")
            },
            "mlflow": mlflow.__version__,
            "k": K,
            "candidates": DEPTH,
            "lists": LISTS,
            "probes": probes,
            "weight": weight,
            "record_text": record_text,
            "flush_every": flush_every,
            "inline_encoder": inline_encoder,
            "order": list(runs),
        },
    }
    (out / "runs.json").write_text(json.dumps(manifest), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("roster", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".replay-cache"))
    parser.add_argument("--probes", type=int, required=True)
    parser.add_argument("--weight", type=float, required=True)
    parser.add_argument("--challenger-first", action="store_true")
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
    if not 1 <= args.probes <= LISTS or not math.isfinite(args.weight) or args.weight < 0:
        parser.error(f"choose 1 to {LISTS} probes and a finite nonnegative weight")
    # One export task per span plus a trace task in the pinned SDK's 1,000-task queue.
    if not 1 <= args.flush_every <= 250:
        parser.error("choose 1 to 250 requests per flush")
    if not os.environ.get("RETRIEVAL_OUTPUT") or not os.environ.get("MLFLOW_TRACKING_URI"):
        parser.error("run through bench.reads.live_study")
    serve(**vars(args))


if __name__ == "__main__":
    main()
