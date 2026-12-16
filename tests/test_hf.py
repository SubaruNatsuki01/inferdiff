import numpy as np

from inferdiff.backends import parse_backend, truncate

TEXTS = ["The quick brown fox jumps over the lazy dog.", "def f(x):\n    return x * 2\n"]


def _run(model, mode="prefill", k=8, **kw):
    b = parse_backend(f"hf:{model}")
    ids = [b.encode(t) for t in TEXTS]
    return b, ids, b.run(ids, k, mode, **kw)


def test_shapes_and_order(tiny_model):
    _, ids, res = _run(tiny_model)
    for i, r in zip(ids, res):
        n = len(i)
        assert r.top_idx.shape == (n, 8) and r.top_logp.shape == (n, 8)
        assert np.all(np.diff(r.top_logp, axis=1) <= 0)
        assert len(r.row_hash) == n
        assert np.array_equal(r.token_ids, i)


def test_deterministic(tiny_model):
    _, _, a = _run(tiny_model)
    _, _, b = _run(tiny_model)
    assert [r.row_hash for r in a] == [r.row_hash for r in b]


def test_gather_matches_top(tiny_model):
    b, ids, res = _run(tiny_model)
    g = b.run(ids, 8, "prefill", gather=[r.top_idx for r in res])
    for r, s in zip(res, g):
        assert s.gathered.tobytes() == r.top_logp.tobytes()


def test_stepwise_close_to_prefill(tiny_model):
    _, _, p = _run(tiny_model, "prefill")
    _, _, s = _run(tiny_model, "stepwise")
    for a, b in zip(p, s):
        assert np.allclose(a.top_logp, b.top_logp, atol=1e-4)
        assert np.array_equal(a.top_idx[:, 0], b.top_idx[:, 0])


def test_batch_pad_runs(tiny_model):
    _, _, a = _run(tiny_model)
    _, _, b = _run(tiny_model, batch_pad=2)
    assert len(b) == len(a)
    for x, y in zip(a, b):
        assert np.array_equal(x.top_idx[:, 0], y.top_idx[:, 0])


def test_truncate():
    ids = np.arange(300, dtype=np.int64)
    assert np.array_equal(truncate(ids, 128), ids[:128])
