"""har_anchor_s1 (stage 1, CPU): does the network's variance head know anything that the HAR formula does not?

Stored predictions of today's default network (the `hygiene` cells of funnel_night_v1: set A folds -10..-2 at seed 0,
and set B' 5 folds x 3 seeds). On each cell every forecaster below is fitted on the CALIBRATION block only and scored
on the out-of-sample block, h1 (15 minutes) first, with mean 0:

  net        the network's own sigma, as served (nothing fitted)
  net_k      the same times one constant fitted on cal by CRPS (is the network only mis-scaled?)
  net_pow    exp(a + b ln sigma_net), a and b fitted on cal by CRPS (is it also too flat or too steep?)
  har        the project's HAR reference (OLS on the log future realised variance, hour dummies; then a constant by CRPS)
  har_net    the HAR regression with ln sigma_net^2 of the three horizons added as regressors
  har_gbm    boosting on the HAR regressors and the network's outputs, target = HAR's residual (cal only): an upper guess
             of what a non-linear residual could still find

CRPSS is against the constant-variance Gaussian of the training block, as in the evaluation report.
The question's answer is the paired difference har_net - har over folds (a fold's seeds averaged first).
Run: python encompass.py <checkout with the stored cells> <binance csv> <out json>
"""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import ndtr
from scipy.stats import t as student

RVW = (15, 60, 240, 1440)
EPS = 1e-12


def crps(y, s):
    s = np.maximum(s, 1e-12)
    z = y / s
    return s * (z * (2 * ndtr(z) - 1) + 2 * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))


def crps_mu(y, mu, s):
    return crps(y - mu, s)


def fit_k(y, s0):
    f = lambda lk: float(np.mean(crps(y, math.exp(lk) * s0)))  # noqa: E731
    return math.exp(minimize_scalar(f, bounds=(-4, 4), method="bounded", options={"xatol": 1e-6}).x)


def context(close, hour, a, steps):
    r = np.zeros(len(close))
    r[1:] = np.diff(np.log(close))
    S = np.concatenate([[0.0], np.cumsum(r ** 2)])
    out = {f"rv{W}": (S[a + 1] - S[np.maximum(a + 1 - W, 0)]) / np.maximum(np.minimum(W, a), 1) for W in RVW}
    for h in steps:
        out[f"frv{h}"] = S[np.minimum(a + h, len(close) - 1) + 1] - S[a + 1]
    out["hour"] = hour[a]
    return out


def design(ctx):
    X = np.stack([np.log(ctx[f"rv{W}"] + EPS) for W in RVW], axis=1)
    H = np.stack([(ctx["hour"] == k).astype(float) for k in range(1, 24)], axis=1)
    return np.column_stack([np.ones(len(X)), X, H])


def ols(X, z):
    return np.linalg.lstsq(X, z, rcond=None)[0]


def main(root, csv, out, with_gbm=True):
    df = pd.read_csv(csv)
    ts = pd.to_datetime(df["timestamp"])
    close, hour = df["close"].to_numpy(float), ts.dt.hour.to_numpy()
    rows = []
    for study in ("funnel_night_v1_screen", "funnel_night_v1_confirm"):
        for d in sorted(glob.glob(str(Path(root) / "runs/scenarios" / study / "*-hygiene__*"))):
            d = Path(d)
            tag = d.name.split("hygiene__")[1]
            fold, seed = int(tag.split("__")[0][1:]), int(tag.split("__s")[1].split("-")[0])
            blocks = json.loads((d / "meta.json").read_text(encoding="utf-8"))["blocks"]
            cal, oos = np.load(d / "predictions_cal.npz"), np.load(d / "predictions_oos.npz")
            scale = float(cal["pred_scale"])
            steps = [int(x) for x in cal["horizon_steps"]]
            ctx_c = context(close, hour, cal["extra__anchor_bar"], steps)
            ctx_o = context(close, hour, oos["extra__anchor_bar"], steps)
            Xc, Xo = design(ctx_c), design(ctx_o)
            nc = np.column_stack([np.log(cal[f"variance_scaled__h{i}"]) for i in range(3)])
            no = np.column_stack([np.log(oos[f"variance_scaled__h{i}"]) for i in range(3)])
            # the training block's anchors: LOOKBACK - 1 = 59 bars after its first bar (the stored block starts at a bar)
            a0 = blocks["train"]["start"] + 59
            tr = np.arange(a0, a0 + blocks["train"]["n"])
            for i, h in enumerate(steps):
                yc, yo = cal["y"][:, i], oos["y"][:, i]
                lc_c, lc_o = cal["last_close"], oos["last_close"]
                ytr = close[tr + h] - close[tr]
                c0 = float(np.mean(crps_mu(yo, ytr.mean(), np.full(len(yo), ytr.std()))))
                s_net_c, s_net_o = np.exp(nc[:, i] / 2) * scale, np.exp(no[:, i] / 2) * scale
                fc = {"net": s_net_o, "net_k": fit_k(yc, s_net_c) * s_net_o}
                lsc = np.log(s_net_c)
                m = lsc.mean()
                o = minimize(lambda q: float(np.mean(crps(yc, np.exp(q[0] + m + q[1] * (lsc - m))))), [0.0, 1.0],
                             method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 300})
                fc["net_pow"] = np.exp(o.x[0] + m + o.x[1] * (np.log(s_net_o) - m))
                z = np.log(ctx_c[f"frv{h}"] + EPS)
                for name, A, B in (("har", Xc, Xo), ("har_net", np.column_stack([Xc, nc]), np.column_stack([Xo, no]))):
                    b = ols(A, z)
                    sc, so = np.sqrt(np.exp(A @ b)) * lc_c, np.sqrt(np.exp(B @ b)) * lc_o
                    fc[name] = fit_k(yc, sc) * so
                    if name == "har":
                        resid, base_c, base_o = z - A @ b, A @ b, B @ b
                if with_gbm and i == 1:
                    from sklearn.ensemble import HistGradientBoostingRegressor
                    g = HistGradientBoostingRegressor(max_iter=60, learning_rate=0.05, max_leaf_nodes=8,
                                                      min_samples_leaf=600, l2_regularization=10.0, random_state=0)
                    Fc, Fo = np.column_stack([Xc[:, 1:5], ctx_c["hour"], nc]), np.column_stack([Xo[:, 1:5], ctx_o["hour"], no])
                    g.fit(Fc, resid)
                    sc = np.sqrt(np.exp(base_c + g.predict(Fc))) * lc_c
                    fc["har_gbm"] = fit_k(yc, sc) * np.sqrt(np.exp(base_o + g.predict(Fo))) * lc_o
                rec = dict(study=study[-7:].strip("_"), fold=fold, seed=seed, h=i, slope=float(o.x[1]))
                rec.update({k: 1.0 - float(np.mean(crps(yo, s))) / c0 for k, s in fc.items()})
                rows.append(rec)
    df = pd.DataFrame(rows)
    res = {}
    for study, g in df.groupby("study"):
        for i in (0, 1, 2):
            q = g[g.h == i].groupby("fold").mean(numeric_only=True)
            cols = [c for c in ("net", "net_k", "net_pow", "har", "har_net", "har_gbm") if c in q and q[c].notna().all()]
            print(f"\n{study} h{i}: {len(q)} folds; mean CRPSS: " + "  ".join(f"{c} {q[c].mean():.4f}" for c in cols)
                  + f"   (slope of net_pow {q['slope'].mean():.2f})")
            for a, b in (("net_k", "net"), ("har", "net"), ("har", "net_k"), ("har_net", "har"), ("har_gbm", "har")):
                if a in cols and b in cols:
                    x = (q[a] - q[b]).to_numpy()
                    hw = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
                    print(f"    {a:8s} - {b:6s} {x.mean():+.4f} [{x.mean() - hw:+.4f}, {x.mean() + hw:+.4f}]  "
                          f"folds > 0: {(x > 0).sum()}/{len(x)}")
                    res[f"{study}_h{i}_{a}-{b}"] = dict(mean=float(x.mean()), lo=float(x.mean() - hw),
                                                       hi=float(x.mean() + hw), pos=int((x > 0).sum()), n=len(x),
                                                       per_fold={int(f): float(v) for f, v in zip(q.index, x)})
    Path(out).write_text(json.dumps(dict(rows=rows, paired=res), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:4])
