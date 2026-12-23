"""NT-090 evidence: pnl_utility's cost and per-sample direction gradient on a flat window, before and after the
relative floor of sigma, and the one rule for a bad window.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-126/pnl_flat_window.py

"Before" is the same code with ``PNL_SIGMA_FLOOR_FRACTION`` 0, which gives back the old absolute floor of 1e-6 exactly
(the floor becomes 0, which is not above 1e-6, so 1e-6 is used): for a flat, finite window the bad-window rule does not
apply, so that is today's computation for it. The batch: 64 window-relative random-walk windows at the bundled file's
scale (the target scaler's sd 257 quote units at a close of 110,000; one-bar returns of sd 5e-4, so the realised sigma
is 0.83 of the typical sigma, the bundled windows' median ratio, ``sigma_ratio_probe.txt``), window 0 flat (every bar
at the last close). Positions p in [0.55, 0.95] (a > 0), PNL_COST_BPS 10, PNL_GAMMA 1, LAMBDA_PNL 1.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import neural_trade  # noqa: E402,F401
import tensorflow as tf  # noqa: E402

import neural_trade.losses.functions as lf  # noqa: E402
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402

B, L, LAST, SCALE, COST = 64, 60, 110_000.0, 257.0, 10.0
OUT = Path(__file__).resolve().parent


def loss_model(cfg):
    inp = tf.keras.Input(shape=(L,))
    outs = [tf.keras.layers.Dense(1)(inp) for _ in range(10)]
    base = tf.keras.Model(inp, outs)
    return CustomTrainModel(base_model=base, pred_scale=SCALE, pred_mean=0.3, config=cfg, inputs=base.inputs,
                            outputs=base.outputs)


def batch(seed=21):
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 5e-4, size=(B, L))
    path = np.cumprod(1.0 + steps, axis=1)
    raw = path * (LAST / path[:, -1:])
    x = ((raw - LAST) / SCALE).astype(np.float32)
    x[0] = 0.0
    y = rng.normal(0.0, 1.0, size=(B, 3)).astype(np.float32)
    lc = np.full((B, 1), LAST, np.float32)
    ext = rng.normal(0.0, 200.0, size=(B, 3)).astype(np.float32)
    dirs = [tf.Variable(rng.uniform(0.55, 0.95, size=(B, 1)).astype(np.float32)) for _ in range(3)]
    return x, y, lc, ext, dirs


def grads(cost, x, y, lc, ext, dirs, source="realized_vol"):
    cfg = Config(LOSS_NAME="pnl_utility", LAMBDA_PNL=1.0, PNL_SIGMA_SOURCE=source, PNL_COST_BPS=cost)
    m = loss_model(cfg)
    heads = []
    for d in dirs:
        heads += [tf.zeros_like(d), d, tf.ones_like(d)]
    with tf.GradientTape() as tape:
        out = m.custom_loss(tf.constant(x), tf.constant(y), tuple(heads), tf.constant(lc), tf.constant(ext))
    g = np.concatenate([gi.numpy() for gi in tape.gradient(out.pnl_val, dirs)], axis=1)
    return g, float(out.pnl_val)


def main():
    x, y, lc, ext, dirs = batch()
    hs = np.array([10.0, 15.0, 20.0])
    typical = SCALE / LAST * np.sqrt(hs / hs.mean())
    lines = ["NT-090: pnl_utility on a flat window (window 0) beside 63 typical windows, PNL_COST_BPS 10, "
             "realized_vol sigma", "typical sigma per horizon (pred_scale * sqrt(h / 15) / last close): "
             + ", ".join(f"h{h:.0f} {t:.6f}" for h, t in zip(hs, typical)), ""]
    for label, fraction in (("before (absolute floor 1e-6)", 0.0), ("after (a tenth of the typical sigma)", 0.1)):
        lf.PNL_SIGMA_FLOOR_FRACTION = fraction
        g_on, u_on = grads(COST, x, y, lc, ext, dirs)
        g_off, u_off = grads(0.0, x, y, lc, ext, dirs)
        c_tilde = (g_on - g_off) * B / 2.0                  # lambda 1, a > 0
        typ_c = (COST / 1e4) / typical
        med_c = np.median(c_tilde[1:], axis=0)
        med_g = np.median(np.abs(g_on[1:]), axis=0)
        lines.append(f"== {label}")
        lines.append("            c~ flat    c~ typical-sigma   c~ median (63 windows)   c~ flat / typical-sigma   "
                     "|grad| flat   |grad| median   |grad| flat / median")
        for j, h in enumerate(hs):
            lines.append(f"h{h:.0f}: {c_tilde[0, j]:>14.4f} {typ_c[j]:>14.4f} {med_c[j]:>18.4f} {c_tilde[0, j] / typ_c[j]:>24.2f}"
                         f" {abs(g_on[0, j]):>16.5f} {med_g[j]:>14.6f} {abs(g_on[0, j]) / med_g[j]:>18.1f}")
        lines.append(f"the flat window's share of the batch's summed |gradient| on the direction heads: "
                     f"{np.abs(g_on[0]).sum() / np.abs(g_on).sum():.3f} (1/64 = {1 / 64:.3f} for an equal share)")
        lines.append(f"pnl_val at cost 10 bps: {u_on:.5f}; at cost 0: {u_off:.5f}")
        lines.append("")
    lf.PNL_SIGMA_FLOOR_FRACTION = 0.1
    lines.append("== one rule for a bad window (after): window 3 gets one bad bar at bar 20 (realized_vol)")
    for kind, bar in (("+inf", np.inf), ("-inf", -np.inf), ("nan", np.nan), ("1e30 (the step sd overflows)", 1e30)):
        xb = x.copy()
        xb[3, 20] = bar
        g, u = grads(COST, xb, y, lc, ext, dirs)
        lines.append(f"{kind:>30}: pnl_val {u:.6f}; window 3's gradient on the three direction heads "
                     f"{g[3, 0]:+.3g} {g[3, 1]:+.3g} {g[3, 2]:+.3g}; every gradient finite: {bool(np.all(np.isfinite(g)))}")
    text = "\n".join(lines)
    print(text)
    (OUT / "pnl_flat_window.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
