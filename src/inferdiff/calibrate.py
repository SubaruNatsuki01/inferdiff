import math

from inferdiff.backends.base import Backend
from inferdiff.metrics import compare_results
from inferdiff.types import Noise, TextResult


def calibrate(backend: Backend, ref: list[TextResult], k: int, mode: str, runs: int = 3) -> Noise:
    """Rounding noise of the reference stack: rerun it with batch shapes 2..runs+1 (same math, other
    summation order in the matrix kernels) and take the worst KL / top-1 / dlogp over the runs."""
    ids = [r.token_ids for r in ref]
    gather = [r.top_idx for r in ref]
    ms = [compare_results(ref, backend.run(ids, k, mode, gather=gather, batch_pad=p)) for p in range(1, runs + 1)]
    for m in ms:
        if m.nonfinite or not all(math.isfinite(v) for v in (m.kl, m.top1_same, m.max_dlogp_top1)):
            raise ValueError("calibration run gave non-finite values: the reference stack is not stable enough")
    return Noise(kl_max=max(m.kl for m in ms), top1_min=min(m.top1_same for m in ms),
                 dlogp_max=max(m.max_dlogp_top1 for m in ms), runs=runs)
