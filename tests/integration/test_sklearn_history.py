"""Offline checks of archive integrity, public names and snapshot transitions."""

import hashlib
import io
import json
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest

from examples import minilm
from examples.sklearn_history import corpus


def _sdist(files: dict[str, str]) -> bytes:
    stream = io.BytesIO()
    with tarfile.open(mode="w:gz", fileobj=stream) as archive:
        for name, text in files.items():
            info = tarfile.TarInfo(f"project-1/sklearn/{name}")
            data = text.encode()
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return stream.getvalue()


def test_static_exports_are_bound_to_public_names() -> None:
    data = _sdist(
        {
            "cluster/__init__.py": """
raise RuntimeError("imports must never execute")
from ._alias import Factory as Model
from ._alias import Unknown
__all__ = ["Model", "Unknown", "Build", "empty"]

class Build:
    '''Fit    a model
    from data.'''

class Hidden:
    "not exported"

def empty():
    pass
""",
            "cluster/_alias.py": "from .._base import create as Factory",
            "_base.py": 'def create():\n    "Build a test model."',
            "tests/fake.py": "This file does not parse.",
        }
    )
    assert corpus._snapshot(data) == {
        "sklearn.cluster.Build": "sklearn.cluster.Build\nFit a model from data.",
        "sklearn.cluster.Model": "sklearn.cluster.Model\nBuild a test model.",
    }


def test_summary_limit() -> None:
    words = " ".join(map(str, range(97)))
    doc = f'__all__ = ["Model"]\nclass Model:\n    "{words}"'
    snapshot = corpus._snapshot(_sdist({"api.py": doc}))
    assert snapshot["sklearn.api.Model"] == f"sklearn.api.Model\n{words.removesuffix(' 96')}"


def test_delta_suppresses_unchanged_and_restores_deleted_docs() -> None:
    rows = corpus._changes(
        [
            (1, {"b": "old", "a": "stable"}),
            (5, {"a": "stable", "b": "new"}),
            (7, {}),
            (9, {}),
            (10, {"b": "new"}),
        ]
    )
    assert rows == [
        corpus.DocumentText("a", 1, 1, "stable"),
        corpus.DocumentText("b", 1, 1, "old"),
        corpus.DocumentText("b", 2, 5, "new"),
        corpus.DocumentText("a", 3, 7, None),
        corpus.DocumentText("b", 3, 7, None),
        corpus.DocumentText("b", 5, 10, "new"),
    ]


def test_pinned_metadata_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _sdist({"api.py": '__all__ = ["fit"]\ndef fit():\n    "Fit."'})
    source = replace(corpus.sources()[0], sha256=hashlib.sha256(data).hexdigest())
    metadata = {
        "urls": [
            {
                "packagetype": "sdist",
                "url": source.url,
                "upload_time_iso_8601": source.uploaded,
                "digests": {"sha256": source.sha256},
            }
        ]
    }
    requests: list[str] = []

    def fetch(url: str, *, timeout: int) -> io.BytesIO:
        requests.append(url)
        return io.BytesIO(data if url == source.url else json.dumps(metadata).encode())

    monkeypatch.setattr(corpus, "urlopen", fetch)
    monkeypatch.setattr(minilm, "urlopen", fetch)
    monkeypatch.setattr(corpus, "sources", lambda: [source])
    corpus._check_pypi(source)
    with pytest.raises(ValueError, match="metadata changed"):
        corpus._check_pypi(replace(source, uploaded="2020-01-01T00:00:00Z"))
    with pytest.raises(ValueError, match="SHA-256"):
        corpus._archive(replace(source, sha256="0" * 64), tmp_path)
    assert not list(tmp_path.iterdir())
    for _ in range(2):
        assert corpus.build(tmp_path) == [
            corpus.DocumentText(
                "sklearn.api.fit", 1, source.available_at, "sklearn.api.fit\nFit."
            )
        ]
    (tmp_path / source.url.split("/")[-1]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256"):
        corpus.build(tmp_path)
    assert requests.count(source.url) == 2
