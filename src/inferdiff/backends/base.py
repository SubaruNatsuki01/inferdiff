import hashlib
from typing import Protocol

import numpy as np
import torch

from inferdiff.types import TextResult


def row_hash(logits_row_fp32: torch.Tensor) -> str:
    """sha256 of one full fp32 logit row: equal hashes = bit-identical logits."""
    return hashlib.sha256(logits_row_fp32.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


def truncate(ids: np.ndarray, max_tokens: int) -> np.ndarray:
    return np.asarray(ids, dtype=np.int64)[:max_tokens]


def results_from_logits(ids: np.ndarray, logits: torch.Tensor, k: int, gather: np.ndarray | None,
                        hashes: bool = True) -> TextResult:
    """logits: [n, vocab] for one text -> TextResult (log-softmax in fp32)."""
    logits = logits.float()
    logp = torch.log_softmax(logits, -1)
    val, idx = torch.topk(logp, k, dim=-1)
    g = None
    if gather is not None:
        g = logp.gather(1, torch.as_tensor(gather, dtype=torch.int64, device=logp.device)).cpu().numpy()
    return TextResult(
        token_ids=np.asarray(ids, dtype=np.int64),
        top_idx=idx.cpu().numpy().astype(np.int64),
        top_logp=val.cpu().numpy().astype(np.float32),
        row_hash=[row_hash(row) for row in logits] if hashes else None,
        gathered=g,
    )


class Backend(Protocol):
    name: str

    def encode(self, text: str) -> np.ndarray: ...

    def run(self, token_ids: list[np.ndarray], k: int, mode: str,
            gather: list[np.ndarray] | None = None, batch_pad: int = 0) -> list[TextResult]: ...

    def describe(self) -> dict: ...

    def torch_model(self) -> torch.nn.Module | None: ...
