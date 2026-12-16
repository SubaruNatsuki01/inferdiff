"""Reference / result directories: logprobs.safetensors + hashes.json + meta.json."""

import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from inferdiff import __version__
from inferdiff.types import TextResult


def texts_sha256(texts: list[str]) -> str:
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()


def save_results(dirpath: Path, results: list[TextResult], meta: dict) -> None:
    d = Path(dirpath)
    d.mkdir(parents=True, exist_ok=True)
    tensors, hashes, missing = {}, [], []
    for i, r in enumerate(results):
        tensors[f"t{i}.ids"] = np.ascontiguousarray(r.token_ids, dtype=np.int64)
        tensors[f"t{i}.idx"] = np.ascontiguousarray(r.top_idx, dtype=np.int64)
        tensors[f"t{i}.logp"] = np.ascontiguousarray(r.top_logp, dtype=np.float32)
        if r.gathered is not None:
            tensors[f"t{i}.gathered"] = np.ascontiguousarray(r.gathered, dtype=np.float32)
        hashes.append(r.row_hash)
        missing.append(r.gather_missing)
    save_file(tensors, str(d / "logprobs.safetensors"))
    (d / "hashes.json").write_text(json.dumps(hashes))
    meta = {**meta, "inferdiff_version": __version__, "n_texts": len(results), "gather_missing": missing}
    if "texts" in meta:
        meta["texts_sha256"] = texts_sha256(meta["texts"])
    (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def load_results(dirpath: Path) -> tuple[list[TextResult], dict]:
    d = Path(dirpath)
    t = load_file(str(d / "logprobs.safetensors"))
    hashes = json.loads((d / "hashes.json").read_text())
    meta = json.loads((d / "meta.json").read_text())
    missing = meta.get("gather_missing", [0] * meta["n_texts"])
    out = [
        TextResult(
            token_ids=t[f"t{i}.ids"], top_idx=t[f"t{i}.idx"], top_logp=t[f"t{i}.logp"], row_hash=hashes[i],
            gathered=t.get(f"t{i}.gathered"), gather_missing=missing[i],
        )
        for i in range(meta["n_texts"])
    ]
    return out, meta
