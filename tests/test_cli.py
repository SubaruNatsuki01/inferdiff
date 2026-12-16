import json
import shutil

from inferdiff.cli import main

SMALL = ["--k", "16", "--max-tokens", "40", "--mode", "prefill"]


def test_record_then_compare_same_model_is_green(tiny_model, tmp_path):
    ref = tmp_path / "ref"
    assert main(["record", "--backend", f"hf:{tiny_model}", "--out", str(ref), *SMALL]) == 0
    assert (ref / "noise.json").exists()
    rep = tmp_path / "out" / "report"
    assert main(["compare", "--ref", str(ref), "--backend", f"hf:{tiny_model}", "--report", str(rep)]) == 0
    assert "GREEN" in (tmp_path / "out" / "report.html").read_text()
    assert json.loads((tmp_path / "out" / "report.json").read_text())["verdict"] == "green"


def test_other_tokenizer_is_an_error(tiny_model, tmp_path):
    ref = tmp_path / "ref"
    main(["record", "--backend", f"hf:{tiny_model}", "--out", str(ref), "--calibrate-runs", "0", *SMALL])
    other = tmp_path / "other"
    shutil.copytree(tiny_model, other)
    tj = json.loads((other / "tokenizer.json").read_text())
    v = tj["model"]["vocab"]
    v["e"], v["t"] = v["t"], v["e"]  # two letters swap ids
    (other / "tokenizer.json").write_text(json.dumps(tj))
    assert main(["compare", "--ref", str(ref), "--backend", f"hf:{other}"]) == 3
