import inspect

import numpy as np
import torch

from inferdiff.backends.base import results_from_logits
from inferdiff.types import TextResult

MODES = ("stepwise", "prefill")


class HfBackend:
    """Hugging Face Transformers. stepwise = one token per forward with the KV cache; prefill = one
    forward over the whole text. batch_pad adds filler rows (the text rolled by one) to change the
    batch shape only -- used to calibrate rounding noise."""

    name = "hf"

    def __init__(self, model: str, dtype: str = "float32", device: str = "cpu", attn: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name, self.dtype, self.device, self.attn = model, dtype, device, attn
        self.tok = AutoTokenizer.from_pretrained(model)
        kw = {"dtype": getattr(torch, dtype)}
        if attn:
            kw["attn_implementation"] = attn
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw).to(device).eval()

    def encode(self, text: str) -> np.ndarray:
        return np.asarray(self.tok.encode(text), dtype=np.int64)

    @torch.inference_mode()
    def _logits(self, ids: np.ndarray, mode: str, batch_pad: int) -> torch.Tensor:
        x = torch.as_tensor(ids, dtype=torch.int64, device=self.device)[None]
        if batch_pad:
            x = torch.cat([x] + [torch.roll(x, j + 1, dims=1) for j in range(batch_pad)])
        if mode == "prefill":
            return self.model(x).logits[0]
        # transformers >= 5.2x calls the KV cache `cache`, older versions `past_key_values`
        key = "cache" if "cache" in inspect.signature(self.model.forward).parameters else "past_key_values"
        past, rows = None, []
        for i in range(x.size(1)):
            out = self.model(x[:, i : i + 1], use_cache=True, **{key: past})
            past = getattr(out, key)
            rows.append(out.logits[0, -1])
        return torch.stack(rows)

    def run(self, token_ids, k, mode, gather=None, batch_pad=0) -> list[TextResult]:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")
        return [
            results_from_logits(ids, self._logits(ids, mode, batch_pad), k, None if gather is None else gather[i])
            for i, ids in enumerate(token_ids)
        ]

    def describe(self) -> dict:
        import transformers

        return {"framework": "transformers", "transformers": transformers.__version__, "torch": torch.__version__,
                "model": self.model_name, "dtype": self.dtype, "device": self.device, "attn": self.attn,
                "modes": list(MODES), "context_length": getattr(self.model.config, "max_position_embeddings", None)}

    def torch_model(self) -> torch.nn.Module:
        return self.model
