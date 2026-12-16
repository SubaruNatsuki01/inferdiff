from types import SimpleNamespace

import numpy as np
import pytest

from inferdiff.backends.vllm import results_from_vllm


def _lp(d):
    return {t: SimpleNamespace(logprob=v) for t, v in d.items()}


def test_conversion_positions_and_gather():
    ids = np.array([7, 3, 5], dtype=np.int64)
    # vLLM: prompt_logprobs[0] is None, prompt_logprobs[i] = distribution that predicted ids[i]
    prompt = [None, _lp({3: -0.1, 9: -2.0, 4: -3.0}), _lp({5: -0.5, 3: -1.0, 8: -4.0})]
    gen = [_lp({1: -0.2, 2: -1.5, 3: -2.5})]  # distribution after the whole prompt = our last position
    gather = np.array([[3, 4], [3, 6], [2, 1]], dtype=np.int64)
    r = results_from_vllm(ids, prompt, gen, k=2, gather=gather)
    assert r.top_idx.tolist() == [[3, 9], [5, 3], [1, 2]]
    assert np.allclose(r.top_logp, [[-0.1, -2.0], [-0.5, -1.0], [-0.2, -1.5]])
    assert r.row_hash is None
    # index 6 is not among the returned tokens at position 1: smallest returned value, counted as missing
    assert np.allclose(r.gathered, [[-0.1, -3.0], [-1.0, -4.0], [-1.5, -0.2]])
    assert r.gather_missing == 1


def test_stepwise_is_rejected():
    pytest.importorskip("vllm")
    from inferdiff.backends.vllm import VllmBackend

    with pytest.raises(ValueError):
        VllmBackend.check_mode("stepwise")


def test_against_hf_never_green(tiny_model):
    pytest.importorskip("vllm")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("vLLM needs a GPU")
    from inferdiff.cli import main

    import tempfile

    with tempfile.TemporaryDirectory() as d:
        main(["record", "--backend", f"hf:{tiny_model}", "--out", d, "--k", "8", "--max-tokens", "32", "--mode", "prefill"])
        assert main(["compare", "--ref", d, "--backend", f"vllm:{tiny_model}"]) in (1, 2)
