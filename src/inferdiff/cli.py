import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

from inferdiff.backends import parse_backend, truncate
from inferdiff.calibrate import calibrate
from inferdiff.metrics import check_compatible, compare_results, verdict
from inferdiff.report import write_html, write_json
from inferdiff.store import load_results, save_results, texts_sha256
from inferdiff.texts import TEXTS
from inferdiff.types import Noise

EXIT = {"green": 0, "yellow": 1, "red": 2}
EXIT_ERROR = 3


def _default_mode(backend) -> str:
    return backend.describe().get("modes", ["prefill"])[0]


def cmd_record(a) -> int:
    texts = json.loads(Path(a.texts).read_text()) if a.texts else TEXTS
    b = parse_backend(a.backend)
    mode = a.mode or _default_mode(b)
    desc = b.describe()
    ctx = desc.get("context_length")
    max_tokens = min(a.max_tokens, ctx) if ctx else a.max_tokens  # never past the model's context
    full = [b.encode(t) for t in texts]
    ids = [truncate(x, max_tokens) for x in full]
    res = b.run(ids, a.k, mode)
    if any(not np.isfinite(r.top_logp).all() for r in res):
        raise ValueError("the reference stack produced non-finite log-probabilities; not saving a reference")
    meta = {"backend": a.backend, "describe": desc, "mode": mode, "k": a.k, "max_tokens": max_tokens,
            "max_tokens_requested": a.max_tokens, "texts": texts, "truncated": [len(f) > len(i) for f, i in zip(full, ids)]}
    save_results(Path(a.out), res, meta)
    if a.calibrate_runs > 0:
        n = calibrate(b, res, a.k, mode, a.calibrate_runs)
        (Path(a.out) / "noise.json").write_text(json.dumps(dataclasses.asdict(n), indent=2))
    print(f"reference written to {a.out} ({len(res)} texts, {sum(len(i) for i in ids)} positions, mode {mode})")
    return 0


def cmd_compare(a) -> int:
    ref, ref_meta = load_results(Path(a.ref))
    noise_path = Path(a.ref) / "noise.json"
    noise = Noise(**json.loads(noise_path.read_text())) if noise_path.exists() else None
    b = parse_backend(a.backend)
    mode = ref_meta["mode"]
    desc = b.describe()
    if mode not in desc.get("modes", [mode]):
        raise ValueError(f"reference was recorded in {mode!r} mode, which backend {a.backend} cannot run")
    texts = ref_meta.get("texts", [])
    if len(texts) != len(ref):
        raise ValueError(f"reference is inconsistent: meta lists {len(texts)} texts, results hold {len(ref)}")
    for t, r in zip(texts, ref):
        enc = b.encode(t)
        if enc is not None and not (len(enc) >= len(r.token_ids)
                                    and (truncate(enc, ref_meta["max_tokens"]) == r.token_ids).all()):
            raise ValueError("tokenizer differs from reference: the candidate encodes the texts to other tokens")
    cand = b.run([r.token_ids for r in ref], ref_meta["k"], mode, gather=[r.top_idx for r in ref])
    cand_meta = {"backend": a.backend, "describe": desc, "mode": mode, "k": ref_meta["k"],
                 "max_tokens": ref_meta["max_tokens"], "texts_sha256": texts_sha256(texts)}
    own = getattr(b, "meta", None)  # only a file candidate brings settings of its own to check
    if own:
        check_compatible(ref_meta, own)
        cand_meta.update(own)
    m = compare_results(ref, cand)
    per = [compare_results([r], [c]) for r, c in zip(ref, cand)]
    v, reasons = verdict(m, noise)
    print(f"{v.upper()}  KL {m.kl:.3g}  top-1 {m.top1_same:.2%}  top-5 {m.top5_same:.2%}  "
          f"max|dlogp| {m.max_dlogp_top1:.3g}  bit-identical {m.bit_identical}")
    for r in reasons:
        print(f"  - {r}")
    if a.report:
        p = Path(a.report)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_json(p.with_suffix(".json"), m, v, reasons, ref_meta, cand_meta, per)
        write_html(p.with_suffix(".html"), m, v, reasons, ref_meta, cand_meta, per)
    return EXIT[v]


def cmd_locate(a) -> int:
    from inferdiff.locate import locate

    ref_b, cand_b = parse_backend(a.ref_backend), parse_backend(a.backend)
    rm, cm = ref_b.torch_model(), cand_b.torch_model()
    if rm is None or cm is None:
        raise ValueError("locate needs PyTorch models on both sides")
    texts = json.loads(Path(a.texts).read_text()) if a.texts else TEXTS
    ids = truncate(ref_b.encode(texts[a.text]), a.max_tokens)
    r = locate(rm, cm, ids, a.tol)
    if r.structure_differs_at:
        print(f"models differ in structure at {r.structure_differs_at}")
    if r.first_mismatch is None and r.structure_differs_at is None:
        print(f"no difference in {r.calls} module outputs")
        return 0
    print(f"first bitwise difference: {r.first_mismatch} (call {r.first_mismatch_index} of {r.calls})")
    print(f"first difference > {a.tol:g} relative: {r.first_over_tol}  (max relative error {r.max_rel_err:.3g})")
    return 2


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="inferdiff", description="Does an optimized LLM inference stack still give "
                                 "the same answers as a reference? Exit codes: 0 green, 1 yellow, 2 red, 3 error.")
    from inferdiff import __version__

    ap.add_argument("--version", action="version", version=f"inferdiff {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="record a reference from a trusted stack")
    r.add_argument("--backend", required=True, help="hf:MODEL[,dtype=..,device=..,attn=..] | vllm:MODEL | file:DIR")
    r.add_argument("--out", required=True)
    r.add_argument("--k", type=int, default=64)
    r.add_argument("--max-tokens", type=int, default=128)
    r.add_argument("--mode", choices=["stepwise", "prefill"], default=None, help="default: stepwise for hf, prefill for vllm")
    r.add_argument("--calibrate-runs", type=int, default=3, help="noise calibration runs, 0 = off")
    r.add_argument("--texts", default=None, help="JSON file with a list of texts (default: built-in set)")
    c = sub.add_parser("compare", help="compare a candidate stack against a reference")
    c.add_argument("--ref", required=True)
    c.add_argument("--backend", required=True)
    c.add_argument("--report", default=None, help="path prefix for report.json / report.html")
    lo = sub.add_parser("locate", help="find the first module whose output differs (PyTorch backends)")
    lo.add_argument("--ref-backend", required=True)
    lo.add_argument("--backend", required=True)
    lo.add_argument("--text", type=int, default=0, help="index of the text to run")
    lo.add_argument("--texts", default=None)
    lo.add_argument("--max-tokens", type=int, default=128)
    lo.add_argument("--tol", type=float, default=1e-3)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return {"record": cmd_record, "compare": cmd_compare, "locate": cmd_locate}[a.cmd](a)
    except Exception as e:  # anything unexpected must not exit 1 (= yellow) or 0
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_ERROR
