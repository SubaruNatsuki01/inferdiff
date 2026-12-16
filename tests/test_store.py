import numpy as np

from inferdiff.store import load_results, save_results
from inferdiff.types import TextResult


def _res(n, k, seed, hashes=True, gathered=False):
    r = np.random.default_rng(seed)
    return TextResult(
        token_ids=r.integers(0, 500, n).astype(np.int64),
        top_idx=r.integers(0, 500, (n, k)).astype(np.int64),
        top_logp=np.sort(r.standard_normal((n, k)).astype(np.float32), axis=1)[:, ::-1].copy(),
        row_hash=[f"{i:064x}" for i in range(n)] if hashes else None,
        gathered=r.standard_normal((n, k)).astype(np.float32) if gathered else None,
        gather_missing=3 if gathered else 0,
    )


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def test_roundtrip_exact(tmp_path):
    rs = [_res(7, 4, 0, hashes=False), _res(5, 4, 1, gathered=True)]
    meta = {"mode": "stepwise", "k": 4}
    save_results(tmp_path, rs, meta)
    got, m = load_results(tmp_path)
    assert len(got) == 2
    for a, b in zip(rs, got):
        assert _same(a.token_ids, b.token_ids)
        assert _same(a.top_idx, b.top_idx)
        assert _same(a.top_logp, b.top_logp)
        assert a.row_hash == b.row_hash
        assert (a.gathered is None) == (b.gathered is None)
        if a.gathered is not None:
            assert _same(a.gathered, b.gathered)
        assert a.gather_missing == b.gather_missing
    assert m["mode"] == "stepwise" and m["k"] == 4
    assert m["inferdiff_version"] == "0.1.0"


def test_texts_are_present():
    from inferdiff.texts import TEXTS

    assert len(TEXTS) == 6 and all(len(t) > 300 for t in TEXTS)
