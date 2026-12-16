import torch

from inferdiff.backends import parse_backend
from inferdiff.cli import main
from inferdiff.export import export_from_logits


def test_export_from_logits_compares_green(tiny_model, tmp_path):
    ref = tmp_path / "ref"
    main(["record", "--backend", f"hf:{tiny_model}", "--out", str(ref), "--k", "16", "--max-tokens", "32",
          "--mode", "prefill"])
    model = parse_backend(f"hf:{tiny_model}").torch_model()

    def logits_fn(ids):  # what a user's own engine provides: [n, vocab] logits for the token ids
        with torch.inference_mode():
            return model(torch.as_tensor(ids)[None]).logits[0]

    export_from_logits(ref, tmp_path / "mine", logits_fn, describe={"engine": "my-engine"})
    assert main(["compare", "--ref", str(ref), "--backend", f"file:{tmp_path / 'mine'}"]) == 0


def test_version_flag(capsys):
    import pytest

    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and "0.1.0" in capsys.readouterr().out
