"""Synthetic checks of the evaluation path (CPU, no model).

1. End to end: evaluate() on a frame with a planted signal returns the AUC computed independently; a frame whose
   P(up) is built from the realised target (planted future information) scores AUC ~1 - nothing in the path
   detects it; a one-bar misaligned prediction is not caught by score_result's last_close check (that check
   compares data with data).
2. Noise calibration: on null predictors (no signal) with a persistent P(up) (AR(1) phi 0.98, like the
   model's) and overlapping 15-bar targets on a volatility-clustered random walk, compare the empirical SD of
   the AUC over independent replicates with (a) the report's moving-block bootstrap SE (block 80, as
   evaluate()'s boot_z) and (b) Hanley-McNeil on n_eff = n_scored // h (statistics.auc_ci).
"""
import json
import sys

import numpy as np
import neural_trade  # noqa: F401
from neural_trade.evaluation.frame import PredictionFrame
from neural_trade.evaluation.report import _boot_metric, evaluate, direction_block
from neural_trade.metrics.direction_labels import direction_labels_np
from neural_trade.metrics.statistics import auc_ci, auc_score, block_bootstrap_counts
from neural_trade.core.config import Config

N, STEPS, DB = 14851, (10, 15, 20), 5.0
rng0 = np.random.default_rng(12345)


def ar1(n, phi, rng):
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1 - phi ** 2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x * np.sqrt(1 - phi ** 2)


def series(rng, n=N, drift_z=None, mu=0.0):
    m = n + 200
    logvol = 0.6 * ar1(m, 0.999, rng)
    sig = 6e-4 * np.exp(logvol)                     # ~6 bps per minute, clustered
    r = sig * rng.standard_normal(m)
    if drift_z is not None:
        r[1:] += mu * sig[1:] * drift_z[:-1]
    close = 20000 * np.exp(np.cumsum(r))
    lc = close[60:60 + n]
    y = np.stack([close[60 + h - 1:60 + h - 1 + n] - lc for h in STEPS], 1)
    return y, lc


def frame_of(y, lc, probs):
    keys = ("h0", "h1", "h2")
    z = {h: np.zeros(len(lc)) for h in keys}
    v = {h: np.ones(len(lc)) for h in keys}
    return PredictionFrame(y, lc, z, {h: probs[i] for i, h in enumerate(keys)}, v, 30.0, 0.0, STEPS, "dev")


def part1():
    rng = np.random.default_rng(1)
    m = N + 200
    z = ar1(m, 0.98, rng)
    y, lc = series(rng, drift_z=z, mu=0.08)
    zt = z[59:59 + N]                                # z at the decision bar
    p = 1 / (1 + np.exp(-3 * zt))
    fr = frame_of(y, lc, [p, p, p])
    rep = evaluate(fr, Config())
    labels = direction_labels_np(y, lc, DB)
    out = {}
    for i, h in enumerate(("h0", "h1", "h2")):
        lab, msk = labels[h]
        out[h] = {"evaluate_auc": rep.metric(h, "direction", "auc"), "independent_auc": auc_score(lab[msk], p[msk]),
                  "n_eff_report": rep.model["horizons"][h]["n_eff"], "n_scored": int(msk.sum())}
    # planted future information
    pf = [1 / (1 + np.exp(-y[:, i] / lc * 1e4)) for i in range(3)]
    out["future_info_auc_h1"] = evaluate(frame_of(y, lc, pf), Config()).metric("h1", "direction", "auc")
    # one-bar misalignment: the prediction of bar t+1 used at bar t
    ps = np.r_[p[1:], p[-1]]
    out["shifted_by_one_auc_h1"] = evaluate(frame_of(y, lc, [ps, ps, ps]), Config()).metric("h1", "direction", "auc")
    return out


def part2(n_rep=150, phi=0.98):
    W = block_bootstrap_counts(N, block=80, n_boot=200)
    res = {h: {"auc": [], "boot_se": [], "hanley_se": []} for h in ("h0", "h1", "h2")}
    for k in range(n_rep):
        rng = np.random.default_rng(1000 + k)
        y, lc = series(rng)
        q = ar1(N, phi, rng)                         # persistent, no signal
        p = 1 / (1 + np.exp(-q))
        fr = frame_of(y, lc, [p, p, p])
        labels = direction_labels_np(y, lc, DB)
        for i, h in enumerate(("h0", "h1", "h2")):
            lab, msk = labels[h]
            a = direction_block(lab, msk, p)["auc"]
            bm = _boot_metric(fr, i, "direction", "auc", labels, W)
            npos, nneg = int(lab[msk].sum()), int((1 - lab[msk]).sum())
            lo, hi = auc_ci(a, npos, nneg, steps=STEPS[i])
            res[h]["auc"].append(a)
            res[h]["boot_se"].append(float(np.nanstd(bm, ddof=1)))
            res[h]["hanley_se"].append((hi - lo) / (2 * 1.959964))
        if k % 25 == 0:
            print("rep", k, file=sys.stderr)
    out = {}
    for h, d in res.items():
        a, b, s = np.array(d["auc"]), np.array(d["boot_se"]), np.array(d["hanley_se"])
        out[h] = {"empirical_sd_auc": float(a.std(ddof=1)), "mean_boot_se_block80": float(b.mean()),
                  "mean_hanley_neff_se": float(s.mean()),
                  "false_pos_rate_boot_z196": float(np.mean(np.abs(a - 0.5) / b > 1.959964)),
                  "false_pos_rate_hanley": float(np.mean(np.abs(a - 0.5) / s > 1.959964)),
                  "n_rep": len(a)}
    return out


if __name__ == "__main__":
    o1 = part1()
    print(json.dumps(o1, indent=1))
    o2 = {f"phi_{phi}": part2(phi=phi) for phi in (0.98, 0.995)}
    print(json.dumps(o2, indent=1))
    json.dump({"part1": o1, "part2": o2}, open("synth_probe.json", "w"), indent=1)
