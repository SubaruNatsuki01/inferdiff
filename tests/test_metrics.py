import numpy as np
import pytest

from inferdiff.metrics import check_compatible, compare_results, verdict
from inferdiff.types import Noise, TextResult

ZERO = Noise(kl_max=0.0, top1_min=1.0, dlogp_max=0.0, runs=3)


def _ref(n=5, k=6, seed=0):
    r = np.random.default_rng(seed)
    logp = np.sort(r.uniform(-8, -0.5, (n, k)).astype(np.float32), axis=1)[:, ::-1].copy()
    idx = np.stack([r.permutation(50)[:k] for _ in range(n)]).astype(np.int64)
    return TextResult(np.arange(n, dtype=np.int64), idx, logp, [f"h{i}" for i in range(n)])


def _cand(ref, logp=None, hashes=None, idx=None):
    logp = ref.top_logp.copy() if logp is None else logp
    return TextResult(ref.token_ids, ref.top_idx.copy() if idx is None else idx, logp,
                      list(ref.row_hash) if hashes is None else hashes, gathered=logp.copy())


def test_identical_is_green():
    ref = _ref()
    m = compare_results([ref], [_cand(ref)])
    assert m.kl == 0.0 and m.bit_identical is True and m.top1_same == 1.0
    assert verdict(m, None)[0] == "green"


def test_hash_differs_logp_same_is_yellow_with_zero_noise():
    ref = _ref()
    m = compare_results([ref], [_cand(ref, hashes=["x"] * 5)])
    assert m.bit_identical is False and m.kl == 0.0
    assert verdict(m, ZERO)[0] == "yellow"


def test_shifted_logp_is_red():
    ref = _ref()
    lp = ref.top_logp.copy()
    lp[:, 0] -= 0.5
    m = compare_results([ref], [_cand(ref, logp=lp, hashes=["x"] * 5)])
    assert m.kl > 0 and verdict(m, Noise(1e-6, 1.0, 1e-4, 3))[0] == "red"


def test_nan_is_red():
    ref = _ref()
    lp = ref.top_logp.copy()
    lp[2, 3] = np.nan
    m = compare_results([ref], [_cand(ref, logp=lp, hashes=["x"] * 5)])
    assert m.nonfinite >= 1
    assert verdict(m, ZERO)[0] == "red"


def test_top1_tie_counts_as_same():
    ref = _ref()
    c = _cand(ref, hashes=["x"] * 5)
    c.top_idx[1, [0, 1]] = c.top_idx[1, [1, 0]]  # candidate lists the other token first ...
    c.top_logp[1, 1] = c.top_logp[1, 0]  # ... because both have the same logp
    c.gathered[1, 0] = c.top_logp[1, 0]
    assert compare_results([ref], [c]).top1_same == 1.0


def test_check_compatible_names_field():
    with pytest.raises(ValueError, match="mode"):
        check_compatible({"mode": "prefill", "k": 4}, {"mode": "stepwise", "k": 4})


def test_uncalibrated_not_identical_is_red():
    ref = _ref()
    m = compare_results([ref], [_cand(ref, hashes=["x"] * 5)])
    v, reasons = verdict(m, None)
    assert v == "red" and any("not calibrated" in r for r in reasons)


def test_gather_missing_is_red():
    ref = _ref()
    c = _cand(ref, hashes=None)
    c.row_hash, c.gather_missing = None, 2
    v, reasons = verdict(compare_results([ref], [c]), ZERO)
    assert v == "red" and any("top-k" in r for r in reasons)
