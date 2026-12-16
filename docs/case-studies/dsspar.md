# Case study: dsspar — a 291 GB MoE model on one consumer PC, bit-identical

**Setting.** dsspar runs DeepSeek-V4.1 (384 routed experts per layer, top-6, FP4 experts; 291 GB of
expert weights) on a single consumer PC: Ryzen 5 7500X3D, Radeon RX 9060 XT 16 GB, 32 GB DDR5,
Samsung 9100 PRO NVMe. Experts stream from the SSD through a RAM and VRAM cache; dense weights live
in VRAM.

**Requirement.** Every speed-up had to leave the model exactly as good as before — not "within 1 %",
but the same results. That ruled out sparsity, skipped experts and lower precision, and forced every
custom GPU kernel to reproduce the reference's arithmetic bit for bit.

**How it was checked.** With dsspar's own checker, the method inferdiff generalizes: top-64
log-probabilities at every position of three fixed texts (100 tokens each, fed one token per pass),
recorded once from the unmodified engine and compared after every change.

**Measured results** (16 Dec 2026, dsspar `tools/quality_check.py`, `results/quality_check.jsonl`):

| | value |
|---|---|
| positions compared | 297 |
| mean KL(reference ‖ optimized) | 0.0 |
| top-1 agreement | 100 % |
| top-5 agreement | 100 % |
| max change of top-1 log-probability | 0.0 |
| decoding speed (median of 6 runs, fixed token sequence) | 4.64 words/s |

Changes that passed this gate include fused MoE kernels that reproduce the reference's tile layout,
an exact replacement for an fp32 BLAS GEMV (a sequential FMA chain), an exact RMSNorm, an io_uring
SSD reader and an FP4 decoder built from float bits. Changes that only reorder a sum were measured
against the reference before being allowed.

**What inferdiff adds.** The same check for any stack — Hugging Face, vLLM, or any engine via the file
format — with a calibrated noise band, reports for audit folders, and `locate` to find the first
module that diverges.
