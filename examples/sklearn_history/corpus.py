"""Reconstruct a history of public API summaries without importing scikit-learn."""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
import tarfile
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from importlib.util import resolve_name
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


@dataclass(frozen=True)
class Source:
    version: str
    url: str
    sha256: str
    uploaded: str
    available_at: int


@dataclass(frozen=True)
class DocumentText:
    id: str
    revision: int
    available_at: int
    text: str | None


def sources() -> list[Source]:
    """In ascending snapshot order. The first release has revision 1."""
    data = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf-8"))
    result = [Source(**row) for row in data]
    last = -1
    for src in result:
        uploaded = datetime.fromisoformat(src.uploaded)
        if (
            uploaded.tzinfo is None
            or src.available_at != math.ceil(uploaded.timestamp())
            or src.available_at <= last
        ):
            raise ValueError(f"invalid snapshot time for {src.version}")
        last = src.available_at
    return result


def _check_pypi(src: Source) -> None:
    """Compare pinned metadata against PyPI on request. Replays need no live API."""
    with urlopen(f"https://pypi.org/pypi/scikit-learn/{src.version}/json", timeout=60) as f:
        files = json.load(f)["urls"]
    (sdist,) = (item for item in files if item["packagetype"] == "sdist")
    if (
        sdist["url"] != src.url
        or sdist["digests"]["sha256"] != src.sha256
        or sdist["upload_time_iso_8601"] != src.uploaded
    ):
        raise ValueError(f"PyPI metadata changed for {src.version}")


def _archive(src: Source, cache: Path) -> bytes:
    path = cache / src.url.rsplit("/", 1)[1]
    cached = path.exists()
    if cached:
        data = path.read_bytes()
    else:
        with urlopen(src.url, timeout=90) as f:
            data = f.read()
    if hashlib.sha256(data).hexdigest() != src.sha256:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    if not cached:
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)
    return data


def _snapshot(data: bytes) -> dict[str, str]:
    """Resolve literal __all__ exports to documented Python definitions."""
    exports: set[str] = set()
    aliases: dict[str, str] = {}
    summaries: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".py"):
                continue
            parts = PurePosixPath(member.name).with_suffix("").parts[1:]
            if not parts or parts[0] != "sklearn" or "tests" in parts:
                continue
            package = ".".join(parts[:-1])
            module = package if parts[-1] == "__init__" else ".".join(parts)
            public = module.count(".") == 1 and not module.startswith("sklearn._")
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError(f"unreadable archive member {member.name}")
            with warnings.catch_warnings():
                # Some historical docstrings contain unescaped backslashes.
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(handle.read(), filename=member.name)
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    doc = ast.get_docstring(node, clean=False)
                    if doc and doc.strip():
                        summaries[f"{module}.{node.name}"] = " ".join(doc.split()[:96])
                elif isinstance(node, ast.ImportFrom):
                    origin = resolve_name("." * node.level + (node.module or ""), package)
                    for item in node.names:
                        aliases[f"{module}.{item.asname or item.name}"] = (
                            f"{origin}.{item.name}"
                        )
                elif (
                    public
                    and isinstance(node, ast.Assign)
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "__all__"
                ):
                    exports.update(
                        f"{module}.{name}" for name in ast.literal_eval(node.value)
                    )

    snapshot: dict[str, str] = {}
    for name in sorted(exports):
        target = name
        seen: set[str] = set()
        while target in aliases and target not in seen and target not in summaries:
            seen.add(target)
            target = aliases[target]
        if target in summaries:
            snapshot[name] = f"{name}\n{summaries[target]}"
    return snapshot


def _changes(snapshots: Iterable[tuple[int, dict[str, str]]]) -> list[DocumentText]:
    result: list[DocumentText] = []
    previous: dict[str, str] = {}
    for revision, (at, current) in enumerate(snapshots, start=1):
        for key in sorted(previous.keys() | current.keys()):
            if previous.get(key) != current.get(key):
                result.append(DocumentText(key, revision, at, current.get(key)))
        previous = current
    return result


def build(cache: Path) -> list[DocumentText]:
    """Read or fetch pinned archives and emit changed summaries and tombstones."""
    return _changes((src.available_at, _snapshot(_archive(src, cache))) for src in sources())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--verify-pypi", action="store_true")
    args = parser.parse_args()
    if args.verify_pypi:
        for source in sources():
            _check_pypi(source)
    rows = build(args.cache)
    live: set[str] = set()
    print("version  active  updated-or-new  removed")
    for index, src in enumerate(sources(), start=1):
        docs = [row for row in rows if row.revision == index]
        updates = {row.id for row in docs if row.text is not None}
        removed = {row.id for row in docs if row.text is None}
        live = (live | updates) - removed
        print(f"{src.version:7}  {len(live):6}  {len(updates):14}  {len(removed):7}")


if __name__ == "__main__":
    main()
