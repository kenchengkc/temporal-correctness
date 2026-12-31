"""Exercise the title-only CQADupStack reader without downloading the archive."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from examples.quora import stack

HEADER = "query-id\tcorpus-id\tscore\r\n"
CORPUS = (
    '{"_id": "7", "title": "π", "text": "body"}\n'
    '{"_id": "2", "title": "second", "text": "another body"}\n'
)
QUERIES = '{"_id": "1", "text": "question"}\n'


def test_corpus_order_namespaces_and_test_roster(tmp_path: Path) -> None:
    path = tmp_path / "stack.zip"
    title = 'Is it valid, "metadata": "字"?'
    raw = json.dumps(
        {"_id": "3", "text": title, "metadata": {"1": {"text": "body"}}},
        ensure_ascii=False,
    )
    with ZipFile(path, "w") as z:
        for forum in reversed(stack.FORUMS):
            root = f"cqadupstack/{forum}"
            z.writestr(f"{root}/corpus.jsonl", CORPUS)
            z.writestr(
                f"{root}/queries.jsonl", QUERIES + raw + '\n{"_id":"4","text":"extra"}\n'
            )
            z.writestr(f"{root}/qrels/test.tsv", HEADER + "3\t2\t1\r\n3\t7\t1\r\n1\t7\t1\r\n")

    docs, questions, labels = stack.load(path)
    assert stack.judgments(path) == labels
    forums = sorted(stack.FORUMS)
    assert len(set(forums)) == 12
    assert list(docs) == [f"{forum}:{i}" for forum in forums for i in (7, 2)]
    assert (
        list(questions)
        == list(labels)
        == [f"{forum}:{i}" for forum in forums for i in (3, 1)]
    )
    for forum in forums:
        assert docs[f"{forum}:7"] == "π"
        assert questions[f"{forum}:3"] == title
        assert labels[f"{forum}:3"] == [f"{forum}:2", f"{forum}:7"]


@pytest.mark.parametrize(
    ("corpus", "queries", "qrels", "error"),
    [
        (CORPUS * 2, QUERIES, "", "duplicate ID"),
        (CORPUS, QUERIES * 2, "", "duplicate ID"),
        ('{"_id":"7","text":"body"}', QUERIES, "", "missing title"),
        (CORPUS, QUERIES, "", "expected BEIR"),
        (CORPUS, QUERIES, "3\t7\t1", "unknown query"),
        (CORPUS, QUERIES, "1\t9\t1", "unknown query or document"),
        (CORPUS, QUERIES, "1\t7\t0", "binary positives"),
        (CORPUS, QUERIES, "1\t7\t1\n1\t7\t1", "binary positives"),
    ],
)
def test_invalid_forum_fails_closed(
    tmp_path: Path, corpus: str, queries: str, qrels: str, error: str
) -> None:
    path = tmp_path / "stack.zip"
    root = f"cqadupstack/{stack.FORUMS[0]}"
    with ZipFile(path, "w") as z:
        z.writestr(f"{root}/corpus.jsonl", corpus)
        z.writestr(f"{root}/queries.jsonl", queries)
        z.writestr(f"{root}/qrels/test.tsv", HEADER + qrels)
    with pytest.raises(ValueError, match=error):
        stack.load(path)
