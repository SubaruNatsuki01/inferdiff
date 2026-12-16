"""Compare your own inference engine with inferdiff, without writing a backend.

1. Record a reference with a stack you trust:
       inferdiff record --backend hf:Qwen/Qwen2.5-0.5B --out ref/ --mode prefill
   (prefill: your engine returns the logits of the whole text in one call)
2. Fill in `my_logits` below with a call into your engine and run:
       python examples/my_engine.py ref/ mine/
3. Compare:
       inferdiff compare --ref ref/ --backend file:mine/ --report out/report
"""
import functools
import sys

import numpy as np

from inferdiff.export import export_from_logits


def my_logits(token_ids: np.ndarray) -> np.ndarray:
    """Return logits [len(token_ids), vocab_size]; row i = logits after feeding token_ids[0..i]."""
    # Replace this with your engine. Here: plain Hugging Face in bfloat16, as a stand-in.
    import torch

    with torch.inference_mode():
        return _model()(torch.as_tensor(token_ids)[None]).logits[0].float().numpy()


@functools.cache
def _model():
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16).eval()


if __name__ == "__main__":
    ref_dir, out_dir = sys.argv[1], sys.argv[2]
    export_from_logits(ref_dir, out_dir, my_logits, describe={"engine": "my-engine 1.0"}, mode="prefill")
    print(f"results written to {out_dir}; now run: inferdiff compare --ref {ref_dir} --backend file:{out_dir}")
