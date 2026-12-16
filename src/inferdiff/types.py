from dataclasses import dataclass

import numpy as np


@dataclass
class TextResult:
    """Per-position results of one text. Row i is the distribution after feeding token_ids[0..i]."""

    token_ids: np.ndarray  # int64 [n]
    top_idx: np.ndarray  # int64 [n, k]
    top_logp: np.ndarray  # float32 [n, k], descending
    row_hash: list[str] | None  # sha256 hex of each full fp32 logit row; None if the backend cannot
    gathered: np.ndarray | None = None  # float32 [n, k]: logp at the reference's top_idx (compare only)
    gather_missing: int = 0  # requested (position, index) pairs the backend could not return


@dataclass
class Metrics:
    positions: int
    kl: float  # mean over positions of KL(reference || candidate), over the reference top-k
    top1_same: float
    top5_same: float
    max_dlogp_top1: float  # largest change of the reference top token's log-probability
    bit_identical: bool | None  # all logit rows bit-identical; None if a side has no hashes
    nonfinite: int  # NaN/inf values in the candidate's results
    gather_missing: int


@dataclass
class Noise:
    """Rounding noise of the reference stack itself (calibrate.py): the yellow band is derived from it."""

    kl_max: float
    top1_min: float
    dlogp_max: float
    runs: int
