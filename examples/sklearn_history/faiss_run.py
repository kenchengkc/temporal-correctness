"""Record top-five Faiss results for revision-replay from JSONL inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from numpy.typing import NDArray

Row = dict[str, Any]
IVF_LISTS = 8
HNSW_LINKS = 16


def _read(path: Path) -> list[Row]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _snapshot(documents: list[Row], cutoff: int) -> list[Row]:
    latest: dict[str, Row] = {}
    for doc in documents:
        if doc["available_at"] is None or doc["available_at"] > cutoff:
            continue
        key = doc["id"]
        if key not in latest or doc["revision"] > latest[key]["revision"]:
            latest[key] = doc
    # Discard deletions only after resolving the highest released revision.
    return [latest[key] for key in sorted(latest) if latest[key]["vector"] is not None]


def _matrix(rows: list[Row]) -> NDArray[np.float32]:
    data = np.asarray([row["vector"] for row in rows], dtype=np.float32)
    if data.ndim != 2 or not data.shape[1] or not np.isfinite(data).all():
        raise ValueError("expected a nonempty matrix of finite vectors")
    return data


def _build_index(
    matrix: NDArray[np.float32],
    *,
    ef_search: int | None = None,
    links: int | None = None,
    nprobe: int | None = None,
) -> Any:
    """Build one inner-product index using only this snapshot's searchable vectors."""
    dim = matrix.shape[1]
    if ef_search is not None:
        index = faiss.IndexHNSWFlat(dim, links or HNSW_LINKS, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 80
        index.hnsw.efSearch = ef_search
    else:
        index = faiss.IndexFlatIP(dim)
        if nprobe is not None:
            if len(matrix) < IVF_LISTS:
                raise ValueError(f"IVF training requires at least {IVF_LISTS} vectors")
            index = faiss.IndexIVFFlat(index, dim, IVF_LISTS, faiss.METRIC_INNER_PRODUCT)
            index.train(matrix)
            index.nprobe = nprobe
    index.add(matrix)
    return index


def trace(
    documents: list[Row],
    queries: list[Row],
    *,
    historical: bool,
    delayed: bool = False,
    readiness: list[Row] | None = None,
    ef_search: int | None = None,
    links: int | None = None,
    nprobe: int | None = None,
    index_sizes: list[dict[str, int]] | None = None,
) -> list[Row]:
    if ef_search is not None and ef_search < 5:
        raise ValueError("ef_search must be at least k (5)")
    if links is not None and (ef_search is None or links < 2):
        raise ValueError("links requires ef_search and must be at least 2")
    if nprobe is not None and (ef_search is not None or not 1 <= nprobe <= IVF_LISTS):
        raise ValueError(f"nprobe must be 1 to {IVF_LISTS} and cannot be used with ef_search")
    ready = None
    if readiness is not None:
        if not historical or delayed:
            raise ValueError("a readiness schedule requires historical mode")
        ready = {(r["id"], r["revision"]): r["ready_at"] for r in readiness}
        published = {
            (d["id"], d["revision"]): d["available_at"]
            for d in documents
            if d["vector"] is not None and d["available_at"] is not None
        }
        if len(ready) != len(readiness) or ready.keys() != published.keys():
            raise ValueError("expected one ready time per published vector")
        if any(t is not None and t < published[key] for key, t in ready.items()):
            raise ValueError("ready time precedes publication")
    if len({(d["id"], d["revision"]) for d in documents}) != len(documents):
        raise ValueError("duplicate document revision")
    if len({q["id"] for q in queries}) != len(queries):
        raise ValueError("duplicate query id")
    vectors = _matrix(queries)
    groups: dict[int, list[int]] = {}
    result: list[Row] = []
    for i, query in enumerate(queries):
        cutoff = query["cutoff"] if historical else 2**63 - 1
        groups.setdefault(cutoff, []).append(i)
        result.append({"id": query["id"], "hits": []})

    final_release = max(
        (doc["available_at"] for doc in documents if doc["available_at"] is not None),
        default=None,
    )
    for cutoff, positions in groups.items():
        live = _snapshot(documents, cutoff)
        if delayed:
            # Simulate an embedding job that missed the last release. Metadata
            # is current, so superseded documents and deletions stay hidden.
            live = [row for row in live if row["available_at"] != final_release]
        if ready is not None:
            live = [
                row
                for row in live
                if (tick := ready[row["id"], row["revision"]]) is not None and tick <= cutoff
            ]
        if index_sizes is not None:
            index_sizes.append(
                {
                    "cutoff": cutoff,
                    "queries": len(positions),
                    "vectors": len(live),
                    "bytes": 0,
                }
            )
        if not live:
            continue
        matrix = _matrix(live)
        if matrix.shape[1] != vectors.shape[1]:
            raise ValueError("document and query dimensions differ")
        index = _build_index(matrix, ef_search=ef_search, links=links, nprobe=nprobe)
        if index_sizes is not None:
            index_sizes[-1]["bytes"] = faiss.serialize_index(index).nbytes
        scores, matches = index.search(vectors[positions], min(5, len(live)))
        # IVF may probe fewer than k vectors. Faiss pads those slots with -1.
        min_label = -1 if nprobe is not None else 0
        if (matches < min_label).any() or (matches >= len(live)).any():
            raise ValueError("Faiss returned an invalid label")
        if not np.isfinite(scores).all():
            raise ValueError("Faiss returned non-finite scores")
        # A Faiss integer label is local to this snapshot. Preserve the exact
        # document revision for auditing after the index is discarded.
        for i, labels in zip(positions, matches, strict=True):
            result[i]["hits"] = [
                {"id": live[j]["id"], "revision": live[j]["revision"]}
                for j in labels
                if j != -1
            ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="contains documents.jsonl and queries.jsonl"
    )
    parser.add_argument("--mode", required=True, choices=["final", "historical", "delayed"])
    parser.add_argument(
        "--readiness", type=Path, help="JSONL readiness log for historical mode"
    )
    search = parser.add_mutually_exclusive_group()
    search.add_argument(
        "--ef-search", type=int, help="use HNSW at this search depth (default: exact)"
    )
    search.add_argument(
        "--nprobe", type=int, help=f"use IVF and search this many of {IVF_LISTS} lists"
    )
    parser.add_argument(
        "--links", type=int, help=f"HNSW M for --ef-search (default: {HNSW_LINKS})"
    )
    parser.add_argument(
        "--index-sizes", action="store_true", help="print serialized index sizes as JSON"
    )
    parser.add_argument("--out", required=True, type=Path, help="new JSONL file")
    args = parser.parse_args()
    faiss.omp_set_num_threads(1)
    sizes: list[dict[str, int]] | None = [] if args.index_sizes else None
    try:
        rows = trace(
            _read(args.directory / "documents.jsonl"),
            _read(args.directory / "queries.jsonl"),
            historical=args.mode != "final",
            delayed=args.mode == "delayed",
            readiness=_read(args.readiness) if args.readiness else None,
            ef_search=args.ef_search,
            links=args.links,
            nprobe=args.nprobe,
            index_sizes=sizes,
        )
        with args.out.open("x", encoding="utf-8") as f:
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=f)
        if sizes is not None:
            total = sum(s["bytes"] for s in sizes)
            print(json.dumps({"serialized_bytes": total, "snapshots": sizes}))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RuntimeError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
