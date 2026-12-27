"""Exhaust a finite revision model in groups of independent IDs.

Run from the repository root with python -m checks.exhaustive_disk --slots 5.
Each octal digit specifies one revision, least significant digit first.
0 = absent, 1 = unknown time, 2/3 = live/deleted at -1, 4/5 at 0, 6/7 at 1.
One archive holds a group of cases, with the decimal case number as ID.
The checksums include group boundaries. Compare runs with identical arguments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from revision_index.disk import DiskIndex
from revision_index.retrieval import Document, Hit

# Exercise every release boundary, an empty snapshot, and all-score ties.
# Deliberately unsorted. Long windows span complete eight-query tiles,
# while edits split them into partial tiles and sparse tails.
PROBES = [
    (1, 1),
    (-1, -1),
    (0, 1),
    (-2, 1),
    (2, 0),
    (1, -1),
    (-1, 0),
    (0, -1),
    (-1, 1),
    (0, 0),
    (1, 0),
    (2, 1),
]


def _rows(cases: range, slots: int) -> list[Document]:
    rows = []
    for slot in [*range(1, slots, 2), *range(0, slots, 2)]:
        # Straddle SQLite's signed boundary. Revisions are ordered by slot.
        revision = 2**63 + slot - slots // 2
        for case in reversed(cases):
            state = (case >> (3 * slot)) & 7
            if not state:
                continue
            at = None if state == 1 else state // 2 - 2
            deleted = state > 1 and state % 2 == 1
            vector = None if deleted else [float(slot % 3 - 1), float(case % 5) / 4]
            rows.append(Document(str(case), revision, at, vector))
    return rows


def _expected(rows: list[Document], cutoff: int, x: int) -> list[Hit]:
    # Rebuild directly from unsorted archive inputs for every cutoff. A
    # deletion wins just like any other revision, then contributes no hit.
    winners: dict[str, int] = {}
    for i, d in enumerate(rows):
        if d.available_at is not None and d.available_at <= cutoff:
            if d.id not in winners or d.revision > rows[winners[d.id]].revision:
                winners[d.id] = i
    hits = []
    for i in winners.values():
        d = rows[i]
        if d.vector is not None and d.available_at is not None:
            a, b = d.vector
            # Small dyadic rationals make all products and sums exact.
            score = a * x + b * abs(x)
            hits.append(Hit(d.id, d.revision, d.available_at, i, score))
    return sorted(hits, key=lambda h: (-h.score, h.id))


def verify(slots: int, start: int, end: int, group: int) -> dict[str, int | str]:
    if not 1 <= slots <= 20 or not 0 <= start < end <= 8**slots or group < 1:
        raise ValueError("require 1 <= slots <= 20, 0 <= start < end <= 8**slots, group >= 1")
    inputs, results = hashlib.sha256(), hashlib.sha256()
    vectors = [[float(x), float(abs(x))] for _, x in PROBES]
    cutoffs = [t for t, _ in PROBES]
    rows_checked = hits_checked = groups = 0
    with TemporaryDirectory() as temp:
        path = Path(temp) / "probe.index"
        for lo in range(start, end, group):
            hi = min(end, lo + group)
            boundary = struct.pack("<QQQ", slots, lo, hi)
            inputs.update(boundary)
            results.update(boundary)
            rows = _rows(range(lo, hi), slots)
            with DiskIndex.build(path, iter(rows), dimension=2) as built:
                inputs.update(bytes.fromhex(built.fingerprint))
            with DiskIndex(path) as store:
                # k includes *every* visible ID. No unseen lower-ranked
                # version can silently escape the differential comparison.
                batches = store.search_many(
                    vectors, cutoffs, k=hi - lo, batch_size=len(PROBES)
                )
                for (cutoff, x), got in zip(PROBES, batches, strict=True):
                    expected = _expected(rows, cutoff, x)
                    count = store.count(cutoff)
                    context = f"slots={slots} cases=[{lo},{hi}) cutoff={cutoff}"
                    if len(got) != len(expected) or count != len(expected):
                        raise AssertionError(
                            f"{context} expected={len(expected)} hits={len(got)} count={count}"
                        )
                    results.update(struct.pack("<qQ", cutoff, count))
                    for rank, (hit, ref) in enumerate(zip(got, expected, strict=True), 1):
                        if hit != ref:
                            raise AssertionError(
                                f"{context} rank={rank} expected={ref} got={hit}"
                            )
                        results.update(
                            struct.pack(
                                "<QQQqd",
                                int(hit.id),
                                hit.revision,
                                hit.row,
                                hit.available_at,
                                hit.score,
                            )
                        )
                    hits_checked += count
            path.unlink()
            rows_checked += len(rows)
            groups += 1
    return {
        "slots": slots,
        "start": start,
        "end": end,
        "group": group,
        "archives": groups,
        "histories": end - start,
        "rows": rows_checked,
        "id_cutoff_pairs": (end - start) * len(PROBES),
        "ranked_lists": groups * len(PROBES),
        "returned_hits": hits_checked,
        "input_sha256": inputs.hexdigest(),
        "result_sha256": results.hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=5, help="revision slots per ID")
    parser.add_argument("--start", type=int, default=0, help="inclusive first case")
    parser.add_argument("--end", type=int, help="exclusive stop (default: all cases)")
    parser.add_argument("--group", type=int, default=2048, help="IDs per archive")
    args = parser.parse_args()
    if not 1 <= args.slots <= 20:
        parser.error("slots must be in [1, 20]")
    end = 8**args.slots if args.end is None else args.end
    if not 0 <= args.start < end <= 8**args.slots or args.group < 1:
        parser.error("invalid case range or nonpositive group size")
    print(json.dumps(verify(args.slots, args.start, end, args.group), sort_keys=True))


if __name__ == "__main__":
    main()
