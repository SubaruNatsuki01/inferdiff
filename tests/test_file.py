import json

from inferdiff.backends import parse_backend
from inferdiff.cli import main
from inferdiff.store import load_results, save_results


def _export(tiny_model, ref_dir, out, k):
    """What an external engine does: run the reference token ids, save with inferdiff's store."""
    ref, meta = load_results(ref_dir)
    res = parse_backend(f"hf:{tiny_model}").run([r.token_ids for r in ref], k, meta["mode"])
    save_results(out, res, {"mode": meta["mode"], "max_tokens": meta["max_tokens"], "texts": meta["texts"]})


def _ref(tiny_model, tmp_path):
    d = tmp_path / "ref"
    main(["record", "--backend", f"hf:{tiny_model}", "--out", str(d), "--k", "16", "--max-tokens", "40",
          "--mode", "prefill"])
    return d


def test_file_from_same_model_is_green(tiny_model, tmp_path):
    ref = _ref(tiny_model, tmp_path)
    _export(tiny_model, ref, tmp_path / "f", 64)
    assert main(["compare", "--ref", str(ref), "--backend", f"file:{tmp_path / 'f'}"]) == 0


def test_file_with_small_topk_is_red(tiny_model, tmp_path):
    ref = _ref(tiny_model, tmp_path)
    _export(tiny_model, ref, tmp_path / "f", 4)
    rep = tmp_path / "r"
    # bit-identical hashes would still be green; drop them as an engine without hashes would
    h = tmp_path / "f" / "hashes.json"
    h.write_text(json.dumps([None] * len(json.loads(h.read_text()))))
    assert main(["compare", "--ref", str(ref), "--backend", f"file:{tmp_path / 'f'}", "--report", str(rep)]) == 2
    assert any("top-k" in r for r in json.loads((tmp_path / "r.json").read_text())["reasons"])
