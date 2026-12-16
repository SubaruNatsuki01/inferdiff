import dataclasses
import html
import json
from pathlib import Path

from inferdiff.types import Metrics

COLORS = {"green": "#1a7f37", "yellow": "#b08800", "red": "#cf222e"}
MEANING = {
    "green": "Bit-identical to the reference: same logits, same answers.",
    "yellow": "Only rounding noise: within the calibrated noise of the reference stack itself.",
    "red": "Quality loss (or not provable): the candidate is not equivalent to the reference.",
}


def write_json(path: Path, metrics: Metrics, verdict: str, reasons: list[str], ref_meta: dict, cand_meta: dict,
               per_text: list[Metrics] | None = None) -> None:
    doc = {"verdict": verdict, "reasons": reasons, "metrics": dataclasses.asdict(metrics),
           "per_text": [dataclasses.asdict(m) for m in per_text or []], "reference": ref_meta, "candidate": cand_meta}
    Path(path).write_text(json.dumps(doc, indent=2, ensure_ascii=False, default=str))


def _row(name: str, m: Metrics) -> str:
    bit = {True: "yes", False: "no", None: "n/a"}[m.bit_identical]
    return (f"<tr><td>{html.escape(name)}</td><td>{m.positions}</td><td>{m.kl:.3g}</td><td>{m.top1_same:.2%}</td>"
            f"<td>{m.top5_same:.2%}</td><td>{m.max_dlogp_top1:.3g}</td><td>{bit}</td></tr>")


def write_html(path: Path, metrics: Metrics, verdict: str, reasons: list[str], ref_meta: dict, cand_meta: dict,
               per_text: list[Metrics] | None = None) -> None:
    """One self-contained file (inline CSS, no external assets) for audit folders."""
    texts = ref_meta.get("texts", [])
    rows = "".join(_row((texts[i][:60] + "…") if i < len(texts) else f"text {i}", m)
                   for i, m in enumerate(per_text or []))
    meta = lambda d: html.escape(json.dumps({k: v for k, v in d.items() if k != "texts"}, indent=2, default=str))
    head = "<tr><th>text</th><th>positions</th><th>KL</th><th>top-1</th><th>top-5</th><th>max |Δlogp| top-1</th><th>bit-identical</th></tr>"
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>inferdiff: {verdict.upper()}</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1f2328}}
.v{{font-size:2.4rem;font-weight:700;color:#fff;background:{COLORS[verdict]};padding:.6rem 1.2rem;border-radius:8px;display:inline-block}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}}td,th{{border-bottom:1px solid #d0d7de;padding:.35rem .5rem;text-align:right}}
td:first-child,th:first-child{{text-align:left}}pre{{background:#f6f8fa;padding:.8rem;overflow:auto;font-size:12px}}</style></head><body>
<h1>inferdiff report</h1><div class="v">{verdict.upper()}</div><p>{MEANING[verdict]}</p>
<ul>{''.join(f'<li>{html.escape(r)}</li>' for r in reasons)}</ul>
<h2>All texts</h2><table>{head}{_row('all', metrics)}</table>
<h2>Per text</h2><table>{head}{rows}</table>
<h2>Reference</h2><pre>{meta(ref_meta)}</pre><h2>Candidate</h2><pre>{meta(cand_meta)}</pre>
</body></html>"""
    Path(path).write_text(doc)
