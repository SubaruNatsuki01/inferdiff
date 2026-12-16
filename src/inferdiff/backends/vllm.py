"""vLLM backend (prefill only). vLLM returns log-probabilities, not logits, so there are no row
hashes (never green) and only the top `4*k` tokens per position: reference tokens outside them are
filled with the smallest returned value and counted in gather_missing (verdict: red)."""

import numpy as np

from inferdiff.types import TextResult

TOPK_FACTOR = 4


def _val(x) -> float:
    return float(getattr(x, "logprob", x))


def results_from_vllm(ids: np.ndarray, prompt_logprobs: list, gen_logprobs: list, k: int,
                      gather: np.ndarray | None) -> TextResult:
    """prompt_logprobs[i] (i >= 1) is the distribution that predicted ids[i], i.e. our position i-1;
    gen_logprobs[0] is the distribution after the whole prompt, our last position."""
    dists = [prompt_logprobs[i] for i in range(1, len(ids))] + [gen_logprobs[0]]
    top_idx = np.zeros((len(ids), k), dtype=np.int64)
    top_logp = np.zeros((len(ids), k), dtype=np.float32)
    g = None if gather is None else np.zeros(gather.shape, dtype=np.float32)
    missing = 0
    for p, d in enumerate(dists):
        items = sorted(((int(t), _val(v)) for t, v in d.items()), key=lambda tv: -tv[1])
        top_idx[p] = [t for t, _ in items[:k]]
        top_logp[p] = [v for _, v in items[:k]]
        if g is not None:
            lookup = dict(items)
            floor = items[-1][1]
            for j, t in enumerate(gather[p]):
                if int(t) in lookup:
                    g[p, j] = lookup[int(t)]
                else:
                    g[p, j] = floor
                    missing += 1
    return TextResult(np.asarray(ids, dtype=np.int64), top_idx, top_logp, None, g, missing)


def tokenizer_name(model: str, engine_kwargs: dict) -> str:
    """The tokenizer vLLM will use: its `tokenizer=` option if given, else the model's."""
    return engine_kwargs.get("tokenizer") or model


class VllmBackend:
    name = "vllm"

    def __init__(self, model: str, dtype: str = "auto", **engine_kwargs):
        from vllm import LLM

        self.model_name, self.dtype, self.kwargs = model, dtype, engine_kwargs
        self._llm_cls, self._llm, self._max = LLM, None, 0
        self.tok = None

    @staticmethod
    def check_mode(mode: str) -> None:
        if mode != "prefill":
            raise ValueError("vLLM backend supports only prefill mode")

    def _engine(self, k: int):
        need = TOPK_FACTOR * k
        if self._llm is None or self._max < need:
            self._llm = self._llm_cls(self.model_name, dtype=self.dtype, max_logprobs=need, **self.kwargs)
            self._max = need
        return self._llm

    def encode(self, text: str) -> np.ndarray:
        if self.tok is None:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(tokenizer_name(self.model_name, self.kwargs))
        return np.asarray(self.tok.encode(text), dtype=np.int64)

    def run(self, token_ids, k, mode, gather=None, batch_pad=0) -> list[TextResult]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        self.check_mode(mode)
        n = TOPK_FACTOR * k
        llm = self._engine(k)
        sp = SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=n, logprobs=n)
        prompts = [TokensPrompt(prompt_token_ids=[int(t) for t in ids]) for ids in token_ids]
        outs = llm.generate(prompts, sp)
        return [results_from_vllm(ids, o.prompt_logprobs, o.outputs[0].logprobs, k,
                                  None if gather is None else gather[i])
                for i, (ids, o) in enumerate(zip(token_ids, outs))]

    def describe(self) -> dict:
        import vllm

        return {"framework": "vllm", "vllm": vllm.__version__, "model": self.model_name, "dtype": self.dtype,
                "modes": ["prefill"], **{k: str(v) for k, v in self.kwargs.items()}}

    def torch_model(self):
        return None
