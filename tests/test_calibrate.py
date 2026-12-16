from inferdiff.backends import parse_backend
from inferdiff.calibrate import calibrate
from inferdiff.metrics import compare_results, verdict
from inferdiff.texts import TEXTS


def test_calibrate_tiny(tiny_model):
    b = parse_backend(f"hf:{tiny_model}")
    ids = [b.encode(t)[:64] for t in TEXTS[:2]]
    ref = b.run(ids, 8, "prefill")
    noise = calibrate(b, ref, 8, "prefill", runs=3)
    assert noise.runs == 3 and noise.kl_max >= 0 and 0 < noise.top1_min <= 1.0 and noise.dlogp_max >= 0
    again = b.run(ids, 8, "prefill", gather=[r.top_idx for r in ref])
    assert verdict(compare_results(ref, again), noise)[0] == "green"
