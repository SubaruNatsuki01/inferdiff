"""Fixes from the final review: every path must fail safe (never exit 0/1 or green/yellow on doubt)."""
import math

import numpy as np
import pytest

from inferdiff import cli
from inferdiff.calibrate import calibrate
from inferdiff.metrics import compare_results, verdict
from inferdiff.types import Noise, TextResult


def _tr(logp, gathered=None, hashes=None, idx=None):
    logp = np.asarray(logp, dtype=np.float32)
    n, k = logp.shape
    return TextResult(np.arange(n, dtype=np.int64), np.arange(n * k, dtype=np.int64).reshape(n, k) if idx is None else idx,
                      logp, hashes, None if gathered is None else np.asarray(gathered, dtype=np.float32))


def test_unexpected_error_exits_3(monkeypatch):
    def boom(spec):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(cli, "parse_backend", boom)
    assert cli.main(["record", "--backend", "hf:x", "--out", "/nonexistent/x"]) == 3


def test_kl_never_negative_when_candidate_puts_more_mass_on_top_k():
    ref = _tr(np.log([[0.5, 0.3]]), hashes=["a"])
    cand = _tr(np.log([[0.6, 0.35]]), gathered=np.log([[0.6, 0.35]]), hashes=["b"], idx=ref.top_idx)
    m = compare_results([ref], [cand])
    assert m.kl > 0  # remainder term: 0.2 * ln(0.2 / 0.05) dominates


def test_nonfinite_noise_never_yellow():
    ref = _tr(np.log([[0.5, 0.3]]), hashes=["a"])
    cand = _tr(np.log([[0.3, 0.5]]), gathered=np.log([[0.3, 0.5]]), hashes=["b"], idx=ref.top_idx[:, ::-1].copy())
    m = compare_results([ref], [cand])
    for noise in (Noise(math.nan, math.nan, math.inf, 3), Noise(math.inf, 0.0, math.inf, 3)):
        assert verdict(m, noise)[0] == "red"


def test_nonfinite_reference_is_red():
    ref = _tr([[np.nan, -1.0]], hashes=["a"])
    cand = _tr([[-0.5, -1.0]], gathered=[[-0.5, -1.0]], hashes=["b"], idx=ref.top_idx)
    m = compare_results([ref], [cand])
    assert m.nonfinite >= 1 and verdict(m, Noise(1.0, 0.0, 1.0, 3))[0] == "red"


def test_zero_positions_is_red():
    m = compare_results([], [])
    assert verdict(m, None)[0] == "red"


class _NanBackend:
    def run(self, ids, k, mode, gather=None, batch_pad=0):
        return [_tr([[np.nan, -1.0]], gathered=[[np.nan, -1.0]], hashes=["x"])]


def test_calibrate_rejects_nonfinite_runs():
    ref = _tr([[-0.5, -1.0]], hashes=["a"])
    with pytest.raises(ValueError, match="non-finite"):
        calibrate(_NanBackend(), [ref], 2, "prefill", runs=1)
