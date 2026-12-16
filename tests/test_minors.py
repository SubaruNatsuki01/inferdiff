import json

from inferdiff.cli import main


def test_record_clamps_to_model_context(tiny_model, tmp_path):
    long = "abcdefghij" * 120  # 1200 byte tokens > the tiny model's 1024 positions
    tf = tmp_path / "t.json"
    tf.write_text(json.dumps([long]))
    out = tmp_path / "ref"
    assert main(["record", "--backend", f"hf:{tiny_model}", "--out", str(out), "--texts", str(tf), "--k", "4",
                 "--max-tokens", "5000", "--mode", "prefill", "--calibrate-runs", "0"]) == 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["max_tokens"] == 1024 and meta["max_tokens_requested"] == 5000
    assert meta["truncated"] == [True]


def test_compare_rejects_text_count_mismatch(tiny_model, tmp_path):
    out = tmp_path / "ref"
    main(["record", "--backend", f"hf:{tiny_model}", "--out", str(out), "--k", "4", "--max-tokens", "16",
          "--mode", "prefill", "--calibrate-runs", "0"])
    m = json.loads((out / "meta.json").read_text())
    m["texts"] = m["texts"][:-1]
    (out / "meta.json").write_text(json.dumps(m))
    assert main(["compare", "--ref", str(out), "--backend", f"hf:{tiny_model}"]) == 3


def test_vllm_encode_uses_tokenizer_option():
    from inferdiff.backends.vllm import tokenizer_name

    assert tokenizer_name("org/model", {}) == "org/model"
    assert tokenizer_name("org/model", {"tokenizer": "org/tok"}) == "org/tok"
