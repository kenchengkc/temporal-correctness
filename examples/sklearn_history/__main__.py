"""Build versioned embeddings and queries from pinned public artifacts on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .corpus import build, sources

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CHECKSUMS = {
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
}


def _artifact(cache: Path, name: str) -> Path:
    path = cache / Path(name).name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            with urlopen(url, timeout=180) as src, temp.open("wb") as dest:
                while chunk := src.read(1 << 20):
                    dest.write(chunk)
            _verify(temp, name)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    else:
        _verify(path, name)
    return path


def _verify(path: Path, name: str) -> None:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CHECKSUMS[name]:
            raise ValueError(f"checksum mismatch for {name}")


def _encode(texts: list[str], cache: Path) -> Iterator[list[float]]:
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
    for start in range(0, len(texts), 16):
        batch = tokenizer.encode_batch(texts[start : start + 16])
        ids = torch.tensor([x.ids for x in batch])
        mask = torch.tensor([x.attention_mask for x in batch])
        with torch.inference_mode():
            tokens = model(input_ids=ids, attention_mask=mask).last_hidden_state
            mean = (tokens * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
            norms = torch.linalg.vector_norm(mean, dim=1, keepdim=True)
            if not torch.isfinite(norms).all() or (norms == 0).any():
                raise ValueError("invalid embedding")
            values = (mean / norms).tolist()
        yield from values


def _write(path: Path, rows: Iterable[dict[str, object]]) -> None:
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for JSONL and labels")
    parser.add_argument("--cache", type=Path, default=Path(".replay-cache"))
    args = parser.parse_args()
    output: Path = args.output
    if output.exists():
        parser.error(f"choose a new directory, {output} exists")
    releases = sources()
    docs = build(args.cache)
    questions = json.loads(Path(__file__).with_name("questions.json").read_text("utf-8"))
    texts = [d.text for d in docs if d.text is not None] + [q["text"] for q in questions]
    print(f"Encoding {len(texts)} summaries and questions with {MODEL}", flush=True)
    vectors = iter(list(_encode(texts, args.cache)))
    output.mkdir(parents=True)
    _write(
        output / "documents.jsonl",
        (
            {
                "id": d.id,
                "revision": d.revision,
                "available_at": d.available_at,
                "vector": None if d.text is None else next(vectors),
            }
            for d in docs
        ),
    )
    queries = [dict(q, vector=v) for q, v in zip(questions, vectors, strict=True)]
    _write(
        output / "queries.jsonl",
        (
            dict(q, id=f"{q['id']}@{s.version}", snapshot=s.version, cutoff=s.available_at)
            for s in releases
            for q in queries
        ),
    )
    labels = {str(i): src.version for i, src in enumerate(releases, 1)}
    (output / "versions.json").write_text(json.dumps(labels, indent=2) + "\n", "utf-8")
    print(f"{len(docs)} rows and {len(queries) * len(releases)} queries in {output}")


if __name__ == "__main__":
    main()
