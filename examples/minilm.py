"""Reproducible CPU embeddings and file I/O shared by the retrieval studies."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CHECKSUMS = {
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


@dataclass(frozen=True)
class DocumentText:
    id: str
    revision: int
    available_at: int
    text: str | None


def cached_file(path: Path, url: str, digest: str) -> Path:
    """Verify downloaded bytes before publishing a cache entry and on every reuse."""

    def verify(source: Path) -> None:
        with source.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {path.name}")

    if path.exists():
        verify(path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with urlopen(url, timeout=180) as src, temp.open("wb") as dest:
            while chunk := src.read(1 << 20):
                dest.write(chunk)
        verify(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def _artifact(cache: Path, name: str) -> Path:
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
    return cached_file(cache / name, url, CHECKSUMS[name])


def load_encoder(cache: Path) -> Callable[[list[str]], list[list[float]]]:
    """Keep the tokenizer and model warm across requests. Pass one batch per call."""
    # Only the explicit, checksummed downloads above need network access.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import BertConfig, BertModel

    torch.set_num_threads(2)
    cache = cache / "minilm"
    tokenizer = Tokenizer.from_file(str(_artifact(cache, "tokenizer.json")))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    config = BertConfig.from_dict(json.loads(_artifact(cache, "config.json").read_bytes()))
    model = BertModel(config)
    weights = load_file(str(_artifact(cache, "model.safetensors")), device="cpu")
    # Old checkpoints persisted this buffer. Verify it before using the built-in one.
    if not torch.equal(weights.pop("embeddings.position_ids"), model.embeddings.position_ids):
        raise ValueError("unexpected position IDs")
    model.load_state_dict(weights, strict=True)
    model.eval()
    del weights

    def embed(texts: list[str]) -> list[list[float]]:
        batch = tokenizer.encode_batch(texts)
        ids = torch.tensor([x.ids for x in batch])
        mask = torch.tensor([x.attention_mask for x in batch])
        with torch.inference_mode():
            tokens = model(input_ids=ids, attention_mask=mask).last_hidden_state
            mean = (tokens * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
            norms = torch.linalg.vector_norm(mean, dim=1, keepdim=True)
            if not torch.isfinite(norms).all() or (norms == 0).any():
                raise ValueError("invalid embedding")
            values: list[list[float]] = (mean / norms).tolist()
        return values

    return embed


def encode(texts: list[str], cache: Path) -> Iterator[list[float]]:
    embed = load_encoder(cache)
    for start in range(0, len(texts), 16):
        yield from embed(texts[start : start + 16])


def write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)
