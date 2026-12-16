"""Anti-goal: a degraded candidate must never be reported green (exit 0) or, for real damage, yellow."""
import pytest
import torch

from conftest import build_tiny
from inferdiff.cli import main

SMALL = ["--k", "16", "--max-tokens", "40", "--mode", "prefill"]


@pytest.fixture(scope="module")
def ref_dir(tiny_model, tmp_path_factory):
    d = tmp_path_factory.mktemp("ref")
    assert main(["record", "--backend", f"hf:{tiny_model}", "--out", str(d), *SMALL]) == 0
    return d


def _perturb(model, tok):
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in model.model.layers[1].parameters():
            p.mul_(1 + 1e-2 * torch.randn(p.shape, generator=g))


def _skip_layer(model, tok):
    with torch.no_grad():  # layer 2 adds nothing to the residual stream = identity
        model.model.layers[2].self_attn.o_proj.weight.zero_()
        model.model.layers[2].mlp.down_proj.weight.zero_()


def _bf16(model, tok):
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).float())


@pytest.mark.parametrize("modify", [_perturb, _skip_layer])
def test_real_damage_is_red(modify, ref_dir, tmp_path):
    cand = build_tiny(tmp_path / "cand", modify=modify)
    assert main(["compare", "--ref", str(ref_dir), "--backend", f"hf:{cand}"]) == 2


def test_bf16_weights_not_green(ref_dir, tmp_path):
    cand = build_tiny(tmp_path / "cand", modify=_bf16)
    assert main(["compare", "--ref", str(ref_dir), "--backend", f"hf:{cand}"]) in (1, 2)


def test_float64_not_green_unless_bit_identical(ref_dir, tiny_model, tmp_path):
    import json

    code = main(["compare", "--ref", str(ref_dir), "--backend", f"hf:{tiny_model},dtype=float64",
                 "--report", str(tmp_path / "r")])
    rep = json.loads((tmp_path / "r.json").read_text())
    assert code != 0 or rep["metrics"]["bit_identical"] is True
