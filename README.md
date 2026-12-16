# inferdiff

[![tests](https://github.com/SubaruNatsuki01/inferdiff/actions/workflows/tests.yml/badge.svg)](https://github.com/SubaruNatsuki01/inferdiff/actions/workflows/tests.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Did making your LLM inference faster make the model worse?**

You switched to a new GPU, wrote a custom kernel, quantized the weights or moved to another serving
framework. Benchmarks look about the same — but is the model really the same? inferdiff answers
that precisely: it compares your optimized stack with a trusted reference at every token position
and gives a clear verdict, plus the first layer where the two start to differ.

| Verdict | Meaning | Exit code |
|---|---|---|
| 🟢 **GREEN** | every logit row is bit-identical to the reference | 0 |
| 🟡 **YELLOW** | differences stay within the rounding noise of the reference stack itself | 1 |
| 🔴 **RED** | quality loss, or equivalence cannot be proven | 2 |
| ⚠️ error | incompatible inputs (other tokenizer, other mode, broken files, …) | 3 |

inferdiff never reports green or yellow on doubt: missing calibration, NaN/inf values, too little
data or any unexpected error all end red or as an error.

## Contents

- [Install](#install)
- [Quickstart (5 minutes)](#quickstart-5-minutes)
- [Step by step](#step-by-step)
- [Reading the report](#reading-the-report)
- [Use it in CI](#use-it-in-ci)
- [Compare your own engine](#compare-your-own-engine)
- [Command reference](#command-reference)
- [How the verdict is made](#how-the-verdict-is-made)
- [FAQ](#faq)
- [Real-model check](#real-model-check-measured-16-dec-2026)
- [Development](#development)

## Install

Requires Python 3.11 or newer and PyTorch.

```bash
pip install "git+https://github.com/SubaruNatsuki01/inferdiff.git"
# optional: vLLM backend
pip install "inferdiff[vllm] @ git+https://github.com/SubaruNatsuki01/inferdiff.git"
```

No GPU? Install the small CPU build of PyTorch first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Quickstart (5 minutes)

Check whether running Qwen2.5-0.5B in bfloat16 changes its answers (runs on a CPU):

```bash
# 1. record a reference with the setup you trust (fp32); this also measures its rounding noise
inferdiff record --backend hf:Qwen/Qwen2.5-0.5B --out ref/

# 2. compare the setup you want to ship
inferdiff compare --ref ref/ --backend hf:Qwen/Qwen2.5-0.5B,dtype=bfloat16 --report out/report

# 3. not green? find the first module whose output differs
inferdiff locate --ref-backend hf:Qwen/Qwen2.5-0.5B --backend hf:Qwen/Qwen2.5-0.5B,dtype=bfloat16
```

Step 2 prints something like

```
RED  KL 0.000997  top-1 99.56%  top-5 87.68%  max|dlogp| 0.519  bit-identical False
  - KL 0.000997 > 2 x noise 3.76e-11
  - top-1 agreement 99.56% < noise floor 100.00%
  - max |dlogp top-1| 0.519 > 2 x noise 3.5e-05
```

and writes `out/report.html` (open it in a browser) and `out/report.json`.

## Step by step

1. **Pick the reference.** The setup whose behaviour you trust — usually the original model in full
   precision with the standard Hugging Face code. Run `inferdiff record` with it once and keep the
   `ref/` directory (it is small: a few MB). Check it into your repo or store it next to the model.
2. **Pick the candidate.** The setup you want to use: other dtype, other attention implementation,
   other device, vLLM, or your own engine (see [Compare your own engine](#compare-your-own-engine)).
3. **Compare.** `inferdiff compare --ref ref/ --backend <candidate>`. The candidate gets exactly the
   same token ids as the reference, so the tokenizer must match (inferdiff checks that).
4. **Act on the verdict.**
   - GREEN: ship it — the results are identical.
   - YELLOW: the candidate only changes the order of floating-point additions; the differences are
     no larger than those the reference stack has itself when the batch size changes.
   - RED: the model behaves differently. Use `inferdiff locate` to see where, and decide whether the
     speed-up is worth it.

Backends are given as `kind:target[,option=value,...]`:

| Backend | Example | Modes | Bit-identical (green) possible | `locate` |
|---|---|---|---|---|
| Hugging Face Transformers | `hf:Qwen/Qwen2.5-0.5B,dtype=bfloat16,device=cuda,attn=eager` | stepwise, prefill | yes | yes |
| vLLM | `vllm:Qwen/Qwen2.5-0.5B,dtype=float16` | prefill | no (vLLM returns log-probs, not logits) | no |
| File (any engine) | `file:mine/` | as written | yes, if your engine gives logits | no |

`hf` options: `dtype` (`float32`, `bfloat16`, `float16`, …), `device` (`cpu`, `cuda`, `cuda:1`, …),
`attn` (`eager`, `sdpa`, `flash_attention_2`, …). A model can be a Hub id or a local directory.
Other `vllm` options are passed to `vllm.LLM(...)`.

## Reading the report

`report.html` is a single file without external assets, suitable for audit folders. It shows:

| Field | Meaning |
|---|---|
| KL | mean KL divergence reference → candidate per position (0 = same distribution) |
| top-1 | share of positions where the most likely next token is the same (ties count as same) |
| top-5 | share of positions where the five most likely tokens are the same set |
| max \|Δlogp\| top-1 | largest change of the reference's top token log-probability |
| bit-identical | all full logit rows identical (`n/a` if a backend cannot give logits) |

plus the same per text, and the exact versions and settings of both sides.

## Use it in CI

The exit code is the verdict, so a pipeline can gate on it. Example (GitHub Actions) that fails on
red and errors, and allows green and yellow:

```yaml
- name: Model equivalence
  run: |
    set +e
    inferdiff compare --ref ref/ --backend hf:./model,dtype=bfloat16 --report out/report
    code=$?
    [ $code -le 1 ] || exit 1
- uses: actions/upload-artifact@v4
  with: { name: inferdiff-report, path: out/ }
```

Use `[ $code -eq 0 ]` instead if only bit-identical results may pass.

## Compare your own engine

No backend needed: run your engine on the reference's token ids and save the logits with one call.

```python
from inferdiff.export import export_from_logits

def my_logits(token_ids):      # int64 array [n]
    return my_engine.logits(token_ids)   # [n, vocab]; row i = logits after token_ids[0..i]

export_from_logits("ref/", "mine/", my_logits, describe={"engine": "my-engine 1.0"}, mode="prefill")
```

```bash
inferdiff compare --ref ref/ --backend file:mine/ --report out/report
```

`mode` says how your engine produced the logits: `prefill` (whole text in one call) or `stepwise`
(one token at a time with a KV cache); record the reference in the same mode (`--mode prefill`).
A complete script is in [examples/my_engine.py](examples/my_engine.py). If your engine can only
return top-k log-probabilities, write `inferdiff.types.TextResult` objects yourself with
`inferdiff.store.save_results` (see [docs/design.md](docs/design.md)); inferdiff then cannot prove
bit-identity, and reference tokens missing from your top-k make the result red.

## Command reference

```
inferdiff record  --backend SPEC --out DIR [--k 64] [--max-tokens 128] [--mode stepwise|prefill]
                  [--calibrate-runs 3] [--texts texts.json]
inferdiff compare --ref DIR --backend SPEC [--report PATH_PREFIX]
inferdiff locate  --ref-backend SPEC --backend SPEC [--text 0] [--texts texts.json]
                  [--max-tokens 128] [--tol 1e-3]
inferdiff --version
```

- `--k`: how many top tokens are stored per position (default 64).
- `--max-tokens`: tokens per text (default 128, never more than the model's context).
- `--mode`: `stepwise` feeds one token at a time with the KV cache (like generation; default for
  `hf`), `prefill` feeds the whole text at once (default for `vllm`).
- `--calibrate-runs`: noise calibration runs (default 3; 0 = off, then only green is possible).
- `--texts`: a JSON list of strings to use instead of the built-in texts (English and German prose,
  Python code, maths, JSON and a chat turn).
- `--report`: writes `PATH_PREFIX.json` and `PATH_PREFIX.html`.
- `locate --tol`: relative difference that counts as "real" (the first bitwise difference is always
  reported too).

## How the verdict is made

- `record` feeds the texts and stores, per position, the top-k log-probabilities and a SHA-256 hash
  of the full fp32 logit row. It then re-runs the same setup with other batch shapes — same maths,
  other summation order — and stores the largest differences as the noise band (`noise.json`).
- `compare` runs the same token ids on the candidate and asks for log-probabilities at the
  reference's top-k tokens. KL is computed over the reference top-k plus the remaining probability
  mass, a lower bound on the full KL that is never negative.
- **Green**: all hashes equal. **Yellow**: KL ≤ 2 × noise, top-1 agreement ≥ the calibrated minimum
  and max Δlogp ≤ 2 × noise. **Red**: everything else, including NaN/inf, missing calibration and
  reference tokens the candidate did not return.
- `locate` runs both models once on one text, records the output of every module in call order and
  reports the first output that differs at all and the first one that differs by more than `--tol`.

More detail: [docs/design.md](docs/design.md).

## FAQ

**Why is my candidate red although benchmark scores are unchanged?** Benchmarks only look at the
final answer of a few tasks. inferdiff compares the full next-token distribution at every position;
in the example above bf16 keeps the top-1 token 99.6 % of the time, but the top-5 set changes at 12 %
of positions. Whether that matters for your use is your call — inferdiff tells you that it changed.

**Can a vLLM candidate be green?** No: vLLM returns log-probabilities, not logits, so bit-identity
cannot be proven. Equal results are yellow at best (with an `hf` reference that was calibrated).

**Is the GPU deterministic enough?** Run `record` and `compare` with the same setup on your GPU: if
it is not green, your stack is not deterministic and you will see by how much.

**How long does it take?** Qwen2.5-0.5B on a desktop CPU: about 2.5 minutes for `record` (including
3 calibration runs) and under a minute for `compare`.

## Real-model check (measured 16 Dec 2026)

Qwen2.5-0.5B, CPU, torch 2.16.0+cpu, transformers 5.27.1. Reference: fp32, stepwise, built-in texts (6 texts, 682 positions, k = 64),
noise calibrated over 3 batch shapes: KL 3.8e-11, top-1 100 %, max Δlogp 3.5e-5.

| Candidate | Verdict | KL | top-1 | top-5 | max Δlogp top-1 | `locate`: first difference |
|---|---|---|---|---|---|---|
| same model, same settings | GREEN | 0 | 100 % | 100 % | 0 | none |
| `attn=eager` instead of the default | YELLOW | 4.1e-11 | 100 % | 100 % | 1.25e-5 | `model.layers.0.self_attn.o_proj` (max rel. 3.5e-6) |
| `dtype=bfloat16` | RED | 1.0e-3 | 99.56 % | 87.68 % | 0.519 | `model.rotary_emb` (max rel. 0.39) |

bf16 keeps the top-1 word at 99.6 % of positions — a benchmark score would barely move — but the
top-5 set changes at 12 % of positions and the top word's log-probability moves by up to 0.52.

## Case studies

- [dsspar: DeepSeek-V4.1 with 291 GB of experts on one consumer PC, bit-identical](docs/case-studies/dsspar.md)

## Development

```bash
git clone https://github.com/SubaruNatsuki01/inferdiff.git && cd inferdiff
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e '.[dev]'
python -m pytest -q      # CPU only, no downloads: tests build a tiny model locally
```

Issues and pull requests are welcome. Please add a test for every change; anything that could let a
worse model pass as green or yellow needs a test with a deliberately degraded model
(see `tests/test_degraded.py`).

## License

Apache-2.0, see [LICENSE](LICENSE).
