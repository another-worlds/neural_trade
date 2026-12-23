"""NT-315: the maths tests of tests/test_seed_ensemble.py, run on serving/ensemble.py loaded alone (no TensorFlow),
before a gated pytest run. Mirrors test_k_identical..., test_the_members_order..., test_direction_is..., the variance
test and the refusals."""
import copy
import importlib.util
import itertools
import sys

import numpy as np
from scipy.special import expit, logit

spec = importlib.util.spec_from_file_location("ens", "D:/Разобрать/nt/nt_315/src/neural_trade/serving/ensemble.py")
m = importlib.util.module_from_spec(spec)
sys.modules["ens"] = m
spec.loader.exec_module(m)
H = ("h0", "h1", "h2")


def members(rng, k=3, n=50):
    out = []
    for _ in range(k):
        raw = {h: rng.normal(0, 20, n) for h in H}
        out.append({"delta_raw": raw, "delta": {h: 0.3 * raw[h] for h in H},
                    "direction_prob": {h: rng.random(n) for h in H},
                    "variance": {h: 0.5 + rng.random(n) for h in H}})
    return out


rng = np.random.default_rng(3)
one = members(rng, k=1)[0]
one["direction_prob"]["h1"][:4] = [0.0, 1.0, 1e-12, 1.0 - 1e-12]
for k in (2, 3, 5):
    out = m.combine_heads([one] * k, pred_scale=7.0)
    for h in H:
        assert np.array_equal(out["delta"][h], one["delta_raw"][h])
        assert np.array_equal(out["direction_prob"][h], one["direction_prob"][h])
        assert np.array_equal(out["variance"][h], one["variance"][h])
print("identical: ok")

ms = members(np.random.default_rng(4), k=4)
ref = m.combine_heads(ms, pred_scale=11.0)
for perm in itertools.permutations(ms):
    out = m.combine_heads(list(perm), pred_scale=11.0)
    for key in ref:
        for h in H:
            assert np.array_equal(out[key][h], ref[key][h]), (key, h)
print("order: ok (24 permutations)")

p = m.mean_logit_prob([np.array([0.0, 0.0, 0.2, 1e-12, 0.9]), np.array([1.0, 0.0, 0.6, 0.3, 0.9])])
assert p[1] == 0.0 and p[4] == 0.9
w0 = expit((logit(m.PROB_CLIP) + logit(1.0 - m.PROB_CLIP)) / 2)
assert abs(p[0] - w0) <= 1e-15 * w0 and abs(p[0] - 0.5) < 1e-10, (p[0], w0)
assert abs(p[2] - expit((logit(0.2) + logit(0.6)) / 2)) <= 1e-15 * p[2]
assert abs(p[3] - expit((logit(m.PROB_CLIP) + logit(0.3)) / 2)) <= 1e-15 * p[3]
print("logit mean: ok")

scale = 4.0
a = {"delta_raw": {"h0": np.array([10.0, -3.0])}, "delta": {"h0": np.array([2.0, -1.0])},
     "direction_prob": {"h0": np.array([0.5, 0.5])}, "variance": {"h0": np.array([1.0, 2.0])}}
b = {"delta_raw": {"h0": np.array([-50.0, 7.0])}, "delta": {"h0": np.array([6.0, 1.0])},
     "direction_prob": {"h0": np.array([0.5, 0.5])}, "variance": {"h0": np.array([3.0, 2.0])}}
out = m.combine_heads([a, b], pred_scale=scale)
want = (np.array([1.0, 2.0]) + np.array([3.0, 2.0])) / 2 + ((np.array([2.0, -1.0]) - np.array([6.0, 1.0])) / 2) ** 2 / scale ** 2
np.testing.assert_allclose(out["variance"]["h0"], want, rtol=1e-15)
np.testing.assert_allclose(out["delta"]["h0"], [-20.0, 2.0], rtol=1e-15)
b2 = copy.deepcopy(b)
b2["delta_raw"]["h0"] = np.array([500.0, -700.0])
assert np.array_equal(m.combine_heads([a, b2], pred_scale=scale)["variance"]["h0"], out["variance"]["h0"])
np.testing.assert_allclose(m.member_spread([[1.0], [3.0]]), [1.0])
np.testing.assert_allclose(m.member_mean([[1.0], [3.0]]), [2.0])
print("mixture: ok")

import re  # noqa: E402

cases = [
    (lambda ms: ms[:1], "at least 2 members"),
    (lambda ms: [ms[0], {**ms[1], "direction_prob": {**ms[1]["direction_prob"], "h1": np.r_[np.nan, ms[1]["direction_prob"]["h1"][1:]]}}],
     r"non-finite value \(member position 1, anchor 0\)"),
    (lambda ms: [ms[0], {**ms[1], "direction_prob": {**ms[1]["direction_prob"], "h0": ms[1]["direction_prob"]["h0"] + 2}}],
     "outside"),
    (lambda ms: [ms[0], {**ms[1], "variance": {h: v[:-1] for h, v in ms[1]["variance"].items()}}], "different lengths"),
    (lambda ms: [ms[0], {k: v for k, v in ms[1].items() if k != "delta_raw"}], r"member position 1: no \['delta_raw'\]"),
]
for change, match in cases:
    ms = members(np.random.default_rng(5), k=2)
    try:
        m.combine_heads(change(ms), pred_scale=1.0)
    except m.EnsembleError as exc:
        assert re.search(match, str(exc)), (match, str(exc))
    else:
        raise AssertionError(f"no refusal for {match}")
    try:
        m.combine_heads(ms, pred_scale=float("nan"))
    except m.EnsembleError as exc:
        assert "pred_scale" in str(exc)
    else:
        raise AssertionError("nan pred_scale accepted")
print("refusals: ok")
print("tensorflow loaded:", "tensorflow" in sys.modules)
