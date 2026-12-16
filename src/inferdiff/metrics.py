import math

import numpy as np

from inferdiff.types import Metrics, Noise, TextResult

NOISE_FACTOR = 2.0  # yellow: within twice the calibrated noise of the reference stack
COMPAT_FIELDS = ("mode", "k", "max_tokens", "texts_sha256")


def check_compatible(ref_meta: dict, cand_meta: dict) -> None:
    for f in COMPAT_FIELDS:
        if f in ref_meta and f in cand_meta and ref_meta[f] != cand_meta[f]:
            raise ValueError(f"reference and candidate differ in {f}: {ref_meta[f]!r} vs {cand_meta[f]!r}")


def compare_results(ref: list[TextResult], cand: list[TextResult]) -> Metrics:
    if len(ref) != len(cand):
        raise ValueError(f"reference has {len(ref)} texts, candidate {len(cand)}")
    kl = top1 = top5 = 0.0
    dmax, n, nonfinite, missing = 0.0, 0, 0, 0
    for r, c in zip(ref, cand):
        if c.gathered is None:
            raise ValueError("candidate results lack log-probs at the reference indices (run with gather)")
        if not np.array_equal(r.token_ids, c.token_ids):
            raise ValueError("reference and candidate were fed different tokens")
        p = r.top_logp.astype(np.float64)
        q = c.gathered.astype(np.float64)
        nonfinite += int((~np.isfinite(c.top_logp)).sum() + (~np.isfinite(c.gathered)).sum()
                         + (~np.isfinite(r.top_logp)).sum())
        missing += c.gather_missing
        with np.errstate(invalid="ignore", divide="ignore"):
            # KL over the reference top-k plus the lumped remainder (1-P) ln((1-P)/(1-Q)): a true lower
            # bound on the full KL per position, never negative (without it positions could cancel)
            pp, qq = np.exp(p), np.exp(q)
            rest_p = np.clip(1.0 - pp.sum(1), 0.0, 1.0)
            rest_q = np.clip(1.0 - qq.sum(1), 0.0, 1.0)
            rest = np.where(rest_p > 0, rest_p * (np.log(rest_p) - np.log(rest_q)), 0.0)
            kl += float(np.maximum((pp * (p - q)).sum(1) + rest, 0.0).sum())
        same1 = (c.top_idx[:, 0] == r.top_idx[:, 0]) | (c.gathered[:, 0] == c.top_logp[:, 0])  # ties count
        top1 += float(same1.sum())
        top5 += float(sum(set(a[:5].tolist()) == set(b[:5].tolist()) for a, b in zip(r.top_idx, c.top_idx)))
        d = np.abs(p[:, 0] - q[:, 0])
        dmax = max(dmax, float(np.nanmax(d)) if np.isfinite(d).any() else float("inf"))
        n += len(r.token_ids)
    if n == 0 or any(x.row_hash is None for x in ref + cand):
        bit = None
    else:
        bit = all(r.row_hash == c.row_hash for r, c in zip(ref, cand))
    return Metrics(positions=n, kl=kl / max(n, 1), top1_same=top1 / max(n, 1), top5_same=top5 / max(n, 1),
                   max_dlogp_top1=dmax, bit_identical=bit, nonfinite=nonfinite, gather_missing=missing)


def verdict(m: Metrics, noise: Noise | None) -> tuple[str, list[str]]:
    """green: bit-identical; yellow: within NOISE_FACTOR x calibrated noise; red: everything else.
    Never green or yellow on doubt (anti-goal: a degraded candidate must not pass)."""
    if m.positions == 0:
        return "red", ["nothing compared (0 positions)"]
    if m.nonfinite:
        return "red", [f"{m.nonfinite} non-finite values (NaN/inf) in the reference or candidate"]
    if m.bit_identical is True:
        return "green", ["all logit rows bit-identical"]
    if m.gather_missing:
        return "red", [f"candidate top-k too small to bound KL ({m.gather_missing} reference tokens missing)"]
    if noise is None:
        return "red", ["not bit-identical and not calibrated (run `inferdiff record` with --calibrate-runs > 0)"]
    vals = (noise.kl_max, noise.top1_min, noise.dlogp_max, m.kl, m.top1_same, m.max_dlogp_top1)
    if not all(math.isfinite(v) for v in vals):
        return "red", ["non-finite noise calibration or metric (re-run `inferdiff record`)"]
    reasons, ok = [], True
    if not m.kl <= NOISE_FACTOR * noise.kl_max:
        ok = False
        reasons.append(f"KL {m.kl:.3g} > {NOISE_FACTOR:g} x noise {noise.kl_max:.3g}")
    if not m.top1_same >= noise.top1_min:
        ok = False
        reasons.append(f"top-1 agreement {m.top1_same:.2%} < noise floor {noise.top1_min:.2%}")
    if not m.max_dlogp_top1 <= NOISE_FACTOR * noise.dlogp_max:
        ok = False
        reasons.append(f"max |dlogp top-1| {m.max_dlogp_top1:.3g} > {NOISE_FACTOR:g} x noise {noise.dlogp_max:.3g}")
    if ok:
        return "yellow", ["differences within calibrated rounding noise"]
    return "red", reasons
