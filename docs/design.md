# inferdiff — design

## Purpose
Teams speed up LLM inference all the time (new GPU, custom kernels, quantization, another serving
framework) and then cannot say for sure whether the model got worse. inferdiff measures exactly that:
it compares an optimized inference stack with a trusted reference, position by position, and says
whether it is bit-identical, only within rounding noise, or genuinely worse — and where the
difference starts.

It grew out of [dsspar](case-studies/dsspar.md), an engine that runs a 291 GB MoE model on one
consumer PC under the rule "no speed-up may change the model's results".

## Goals
- A command-line tool in Python, open source (Apache-2.0).
- `inferdiff record` stores, for a fixed set of texts, the top-k log-probabilities at every position
  plus a hash of every full logit row (texts fed token by token, or in one prefill pass).
- `inferdiff compare` produces the same values on the candidate and decides:
  - **green / bit-identical:** all logit rows identical
  - **yellow / rounding noise:** KL, top-1 agreement and top-token log-probability change within a
    calibrated noise band
  - **red / quality loss:** anything else, with KL, top-1/top-5 agreement and max |Δ logp|
- The noise band is calibrated, not guessed: the reference stack is re-run with other batch shapes
  (same math, other summation order) and the band is derived from those measurements.
- `inferdiff locate` (backends that expose the model): compares the outputs of every module of both
  models in call order and reports the **first** one that differs.
- Report as a self-contained HTML file plus JSON (for CI and audit folders).
- Backends: Hugging Face Transformers (reference and candidate), vLLM (candidate), and a file format
  any other engine can write.

## Non-goals (v0.1)
- No task benchmarks (that is what lm-eval-harness is for); inferdiff measures distribution
  equivalence against a reference.
- No web service, accounts or billing.
- llama.cpp, TensorRT-LLM and output-only API endpoints come later (the file format covers them today).

## Anti-goals
- **False green.** A candidate that is worse must never pass as green or yellow. Every doubtful case
  (non-finite values, missing calibration, too small a top-k, unexpected errors) ends red or as an
  error — never exit code 0 or 1. Tests deliberately degrade a model (perturbed weights, a skipped
  layer, bf16 weights) to keep it that way.
- Invented numbers in case studies — only measured values.

## Approaches considered
1. **Own CLI with backend adapters** (chosen): small, runs locally, fits into CI, `locate` works
   through hooks on PyTorch modules.
2. A plugin for lm-eval-harness: more reach, but that harness is built for task accuracy, not for
   comparing logits or locating differences.
3. A hosted service: would require companies to upload models and means running a service.

## Decisions
- Python ≥ 3.11, `pyproject.toml`, pytest; tests use a tiny model built locally (no download), so CI
  runs on CPU.
- Reference format: `logprobs.safetensors` + `meta.json` + `hashes.json` + `noise.json`; default
  k = 64 and 128 tokens per text (never more than the model's context).
- KL is computed over the reference top-k plus the lumped remaining mass, a lower bound on the full
  KL that is never negative.
- Yellow = KL ≤ 2 × noise, top-1 agreement ≥ the calibrated minimum, max Δlogp ≤ 2 × noise.
- `locate` scans all module outputs in call order (one forward pass per model) rather than bisecting.
