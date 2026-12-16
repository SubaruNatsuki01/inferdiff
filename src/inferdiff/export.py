"""Write results for `--backend file:DIR` from any engine that can return logits."""

import hashlib
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from inferdiff.backends.base import results_from_logits
from inferdiff.store import load_results, save_results


def gather_sha256(gather: list[np.ndarray]) -> str:
    """Fingerprint of the reference indices the stored log-probs were taken at."""
    h = hashlib.sha256()
    for g in gather:
        h.update(np.ascontiguousarray(g, dtype=np.int64).tobytes())
    return h.hexdigest()


def export_from_logits(ref_dir: Path, out_dir: Path, logits_fn: Callable[[np.ndarray], object],
                       describe: dict | None = None, mode: str | None = None) -> None:
    """Run your engine on the reference's token ids and save the results for `inferdiff compare`.

    logits_fn(token_ids) gets an int64 array [n] and returns logits [n, vocab] (torch tensor or numpy
    array; row i = the logits after feeding token_ids[0..i]). Row hashes are taken from the logits as
    fp32, so a bit-identical engine is reported green. mode: how your engine produced the logits
    ("stepwise" or "prefill"); defaults to the reference's mode."""
    ref, meta = load_results(Path(ref_dir))
    gather = [r.top_idx for r in ref]
    results = []
    for r, g in zip(ref, gather):
        out = logits_fn(r.token_ids)
        logits = out if torch.is_tensor(out) else torch.as_tensor(np.asarray(out))
        results.append(results_from_logits(r.token_ids, logits.detach().cpu(), meta["k"], g))
    save_results(Path(out_dir), results, {
        "mode": mode or meta["mode"], "max_tokens": meta["max_tokens"], "texts": meta["texts"],
        "describe": describe or {}, "gather_sha256": gather_sha256(gather),
    })
