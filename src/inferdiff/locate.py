from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class LocateResult:
    first_mismatch: str | None  # first module (call order) whose output is not bit-identical
    first_mismatch_index: int  # its position in the call order, -1 if none
    first_over_tol: str | None  # first module whose relative difference exceeds tol
    max_rel_err: float
    calls: int
    structure_differs_at: str | None  # first call where the two models run different modules


def _first_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    vals = out.values() if isinstance(out, dict) else out if isinstance(out, (tuple, list)) else ()
    for v in vals:
        t = _first_tensor(v)
        if t is not None:
            return t
    return None


@torch.inference_mode()
def _trace(model: nn.Module, ids: np.ndarray) -> list[tuple[str, torch.Tensor]]:
    calls, hooks = [], []
    for name, mod in model.named_modules():
        def hook(_m, _inp, out, name=name):
            t = _first_tensor(out)
            if t is not None:
                calls.append((name, t.detach().float().cpu().clone()))
        hooks.append(mod.register_forward_hook(hook))
    try:
        dev = next(model.parameters()).device
        model(torch.as_tensor(ids, dtype=torch.int64, device=dev)[None])
    finally:
        for h in hooks:
            h.remove()
    return calls


def locate(ref_model: nn.Module, cand_model: nn.Module, token_ids: np.ndarray, tol: float = 1e-3) -> LocateResult:
    """Run one prefill forward on both models, record every module's output in call order and
    report the first one that differs (bitwise) and the first one off by more than tol (relative)."""
    a, b = _trace(ref_model, token_ids), _trace(cand_model, token_ids)
    first = over = structure = None
    first_i, worst = -1, 0.0
    for i, ((na, ta), (nb, tb)) in enumerate(zip(a, b)):
        if na != nb or ta.shape != tb.shape:
            structure = na if na != nb else f"{na} (shape {tuple(ta.shape)} vs {tuple(tb.shape)})"
            break
        if first is None and not torch.equal(ta, tb):
            first, first_i = na, i
        rel = float((ta - tb).abs().max() / (ta.abs().max() + 1e-12)) if ta.numel() else 0.0
        worst = max(worst, rel)
        if over is None and rel > tol:
            over = na
    if structure is None and len(a) != len(b):
        structure = f"call {min(len(a), len(b))} (one model runs more modules)"
    return LocateResult(first, first_i, over, worst, len(a), structure)
