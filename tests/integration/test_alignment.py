"""Check the Polars alignment study against the original Faiss results."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from revision_index.replay import Reference

from examples.sklearn_history import alignment, corpus, report


def test_alignment_against_independent_sets() -> None:
    rows = report.load_report()["queries"]
    path = Path(report.__file__).with_name("delayed.jsonl")
    runs = [json.loads(line) for line in path.read_bytes().splitlines()]
    hits = {r["id"]: {(h["id"], h["revision"]) for h in r["hits"]} for r in runs}
    publications = {i: src.available_at for i, src in enumerate(corpus.sources(), 1)}
    assert len(rows) == len(hits) == 210
    assert len({q["text"] for q in rows}) == 30
    totals = []
    for policy in ("By query ID", "Earliest by text", "Latest by text"):
        slots = by_id = exact = future = 0
        for q in rows:
            group = sorted(
                (r for r in rows if r["text"] == q["text"]), key=lambda r: int(r["cutoff"])
            )
            source = {
                "By query ID": q,
                "Earliest by text": group[0],
                "Latest by text": group[-1],
            }
            observed = hits[source[policy]["id"]]
            targets = {(h["id"], int(h["revision"])) for h in q["as_of"]}
            slots += len(observed)
            by_id += len({k for k, _ in observed} & {k for k, _ in targets})
            exact += len(observed & targets)
            future += sum(publications[rev] > int(q["cutoff"]) for _, rev in observed)
        totals.append((policy, slots, by_id, exact, future))
    assert totals == [
        ("By query ID", 1050, 1015, 1015, 0),
        ("Earliest by text", 1050, 821, 511, 0),
        ("Latest by text", 1050, 750, 581, 313),
    ]
    assert alignment.study(rows[::-1]).rows() == totals


def test_ambiguous_source_rejected() -> None:
    rows = report.load_report()["queries"]
    with pytest.raises(ValueError, match="duplicate"):
        alignment.study(rows + [rows[0]])
    with pytest.raises(ValueError, match="same cutoff"):
        alignment.study(rows + [{**rows[0], "id": "extra"}])
    rows[0]["observed"][1] = rows[0]["observed"][0]
    with pytest.raises(ValueError, match="distinct"):
        alignment.study(rows)


def test_recording_must_reproduce_the_exact_panel_in_any_order() -> None:
    rows = report.load_report()["queries"]
    spans = [
        (
            q["id"],
            int(q["cutoff"]),
            tuple(Reference(h["id"], int(h["revision"])) for h in q["observed"]),
        )
        for q in rows
    ]
    alignment.verify(rows, reversed(spans))
    key, tick, hits = spans[0]
    with pytest.raises(ValueError, match="missing"):
        alignment.verify(rows, spans[1:])
    with pytest.raises(ValueError, match="duplicate"):
        alignment.verify(rows, spans + [spans[0]])
    with pytest.raises(ValueError, match="cutoff"):
        alignment.verify(rows, [(key, tick + 1, hits), *spans[1:]])
    with pytest.raises(ValueError, match="hits"):
        alignment.verify(rows, [(key, tick, hits[::-1]), *spans[1:]])


def test_export_only_ids_and_cutoffs(tmp_path: Path) -> None:
    output = tmp_path / "queries.jsonl"
    cmd = [
        sys.executable,
        "-m",
        "examples.sklearn_history.alignment",
        "--queries",
        str(output),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "Latest by text" in result.stdout
    saved = output.read_bytes()
    assert [json.loads(line) for line in saved.splitlines()] == [
        {"id": q["id"], "cutoff": int(q["cutoff"])} for q in report.load_report()["queries"]
    ]
    assert subprocess.run(cmd, capture_output=True).returncode == 2
    assert output.read_bytes() == saved
