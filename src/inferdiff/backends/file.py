"""Results saved by another engine with inferdiff.store.save_results (no adapter needed)."""

from pathlib import Path

import numpy as np

from inferdiff.export import gather_sha256
from inferdiff.store import load_results
from inferdiff.types import TextResult


class FileBackend:
    name = "file"

    def __init__(self, dirpath: str):
        self.dir = Path(dirpath)
        self.results, m = load_results(self.dir)
        self.meta = {f: m[f] for f in ("mode", "max_tokens", "texts_sha256") if f in m}
        self.gather_sha = m.get("gather_sha256")
        self._describe = {"framework": "file", "path": str(self.dir), **m.get("describe", {}),
                          "modes": [m.get("mode", "prefill")]}

    def encode(self, text: str):
        return None  # tokens come with the file; compare checks them against the reference

    def run(self, token_ids, k, mode, gather=None, batch_pad=0) -> list[TextResult]:
        if len(token_ids) != len(self.results):
            raise ValueError(f"file has {len(self.results)} texts, reference {len(token_ids)}")
        out = []
        for i, (ids, r) in enumerate(zip(token_ids, self.results)):
            if not np.array_equal(ids, r.token_ids):
                raise ValueError(f"text {i}: the file was computed on other tokens than the reference")
            g, missing = None, 0
            if gather is not None and r.gathered is not None and self.gather_sha == gather_sha256(gather):
                g = r.gathered  # written by export_from_logits at exactly these reference indices
            elif gather is not None:
                g = np.zeros(gather[i].shape, dtype=np.float32)
                for p in range(len(ids)):
                    lookup = dict(zip(r.top_idx[p].tolist(), r.top_logp[p].tolist()))
                    floor = float(r.top_logp[p].min())
                    for j, t in enumerate(gather[i][p].tolist()):
                        if t in lookup:
                            g[p, j] = lookup[t]
                        else:
                            g[p, j] = floor
                            missing += 1
            out.append(TextResult(r.token_ids, r.top_idx[:, :k], r.top_logp[:, :k], r.row_hash, g, missing))
        return out

    def describe(self) -> dict:
        return self._describe

    def torch_model(self):
        return None
