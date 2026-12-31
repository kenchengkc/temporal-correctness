"""Build the immutable archive, corpus matrix and two disjoint query rosters."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray
from revision_index.disk import DiskIndex
from revision_index.retrieval import Document

from examples.minilm import encode, load_encoder, write_jsonl

from . import stack
from .data import DIMENSION, dataset, judgments, texts
from .search import build_ivf


def _corpus(corpus: dict[str, str], cache: Path) -> NDArray[np.float32]:
    # Group similar lengths to save padding, then restore archive order for Faiss IDs.
    documents = list(corpus.values())
    order = sorted(range(len(documents)), key=lambda i: len(documents[i]))
    vecs = np.empty((len(order), DIMENSION), dtype=np.float32)
    vectors = encode([documents[i] for i in order], cache)
    for i, vector in zip(order, vectors, strict=True):
        vecs[i] = vector
    return vecs


def build_archive(root: Path, corpus: dict[str, str], matrix: NDArray[np.float32]) -> None:
    documents = (Document(key, 1, 0, v) for key, v in zip(corpus, matrix, strict=True))
    with DiskIndex.build(root / "docs.ri", documents, dimension=DIMENSION) as archive:
        archive.verify()


def build_rosters(
    root: Path,
    source: Path,
    cache: Path,
    *,
    forums: tuple[dict[str, str], dict[str, list[str]]] | None = None,
) -> None:
    if forums is None:
        query_text = texts(source, "queries")
        dev, test = (judgments(source, split) for split in ("dev", "test"))
        if dev.keys() & test.keys() or dev.keys() | test.keys() != query_text.keys():
            raise ValueError("expected two disjoint splits covering all queries")
    else:
        query_text, test = forums
        dev = {}
    embed = load_encoder(cache)

    def rows(split: str, labels: dict[str, list[str]]) -> Iterator[dict[str, Any]]:
        for key, relevant in labels.items():
            # Match the serving path exactly, including its single-query batch size.
            (vector,) = embed([query_text[key]])
            name = split if forums is None else key.split(":", 1)[0]
            yield dict(id=key, cutoff=0, snapshot=name, relevant=relevant, vector=vector)

    if dev:
        write_jsonl(root / "dev.jsonl", rows("dev", dev))
    write_jsonl(root / "test.jsonl", rows("test", test))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dataset", choices=("quora", "cqadupstack"), default="quora")
    parser.add_argument("--cache", type=Path, default=Path(".replay-cache"))
    args = parser.parse_args()
    if os.path.lexists(args.out):
        parser.error("use a new output directory")
    forums = None
    if args.dataset == "cqadupstack":
        source = stack.dataset(args.cache)
        corpus, queries, labels = stack.load(source)
        forums = queries, labels
    else:
        source = dataset(args.cache)
        corpus = texts(source, "corpus")
    start = perf_counter()
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        root = Path(tmp) / "data"
        root.mkdir(mode=0o700)
        matrix = _corpus(corpus, args.cache)
        encoded = perf_counter()
        np.save(root / "corpus.npy", matrix)
        build_archive(root, corpus, matrix)
        # Build in staging so an interrupted write cannot leave a usable partial index.
        if forums is None:
            with ProcessPoolExecutor(
                max_workers=1, mp_context=get_context("spawn")
            ) as worker:
                worker.submit(build_ivf, root).result()
        built = perf_counter()
        build_rosters(root, source, args.cache, forums=forums)
        if os.path.lexists(args.out):
            raise FileExistsError(args.out)
        root.rename(args.out)
    print(
        json.dumps(
            dict(
                documents=len(corpus),
                encode_seconds=encoded - start,
                build_seconds=built - encoded,
                roster_seconds=perf_counter() - built,
            )
        )
    )


if __name__ == "__main__":
    main()
