import numpy as np
import torch

from conftest import build_tiny
from inferdiff.backends import parse_backend
from inferdiff.cli import main
from inferdiff.locate import locate

IDS = np.arange(5, 45, dtype=np.int64)


def test_identical_models_have_no_mismatch(tiny_model):
    a = parse_backend(f"hf:{tiny_model}").torch_model()
    b = parse_backend(f"hf:{tiny_model}").torch_model()
    r = locate(a, b, IDS)
    assert r.first_mismatch is None and r.first_over_tol is None and r.structure_differs_at is None
    assert r.calls > 0


def _down2(model, tok):
    with torch.no_grad():
        model.model.layers[2].mlp.down_proj.weight.mul_(1.05)


def test_finds_perturbed_layer(tiny_model, tmp_path):
    cand = build_tiny(tmp_path / "c", modify=_down2)
    r = locate(parse_backend(f"hf:{tiny_model}").torch_model(), parse_backend(f"hf:{cand}").torch_model(), IDS)
    assert r.first_mismatch.startswith("model.layers.2.")
    assert r.first_over_tol is not None


def test_cli_locate_exit_codes(tiny_model, tmp_path):
    cand = build_tiny(tmp_path / "c", modify=_down2)
    assert main(["locate", "--ref-backend", f"hf:{tiny_model}", "--backend", f"hf:{tiny_model}"]) == 0
    assert main(["locate", "--ref-backend", f"hf:{tiny_model}", "--backend", f"hf:{cand}"]) == 2
