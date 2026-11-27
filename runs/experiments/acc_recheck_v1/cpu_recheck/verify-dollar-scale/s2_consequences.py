"""Consequences of the dollar scale: input magnitudes, direction BCE / logit extremity, variance-head
dispersion, per fold and per input-scale bin, from the CSV and the stored control cells."""
import glob
import json
import os

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize_scalar
from scipy import stats

CSV = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
CELLS = sorted(glob.glob("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/*control__f-9*__s0"))
OUT = "D:/Разобрать/nt/acc_scratch/verify-dollar-scale"
H = (10, 15, 20)
L = 60
DB = 5.0 / 1e4
LN2 = np.log(2.0)
rng = np.random.default_rng(1)

df = pd.read_csv(CSV, usecols=["timestamp", "close"])
ts = pd.to_datetime(df["timestamp"]).values
close = df["close"].to_numpy(np.float64)
del df
pos = pd.Series(np.arange(len(ts)), index=ts)


def block_bars(b):
    a = int(pos[np.datetime64(b["first_timestamp"])])
    z = int(pos[np.datetime64(b["last_timestamp"])])
    return np.arange(a, z + 1)


def window_feats(d, scale):
    W = sliding_window_view(close[d[0] - L + 1: d[-1] + 1], L)  # rows = windows ending at d
    assert len(W) == len(d)
    x = (W - W[:, -1:]) / scale
    maxabs = np.abs(x).max(1)
    rv = np.diff(x, axis=1).std(1)
    skip30 = np.abs(x[:, -1] - x[:, -31])
    return dict(maxabs=maxabs, rv=rv, skip30=skip30)


def bce(p, yv):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(yv * np.log(p) + (1 - yv) * np.log(1 - p))


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_T(lg, yv):
    f = lambda t: bce(1 / (1 + np.exp(-lg / t)), yv).mean()
    return minimize_scalar(f, bounds=(0.05, 1000), method="bounded").x


def labels(y, lc):
    ret = y / lc
    return (ret > DB).astype(float), np.abs(ret) > DB


res = []
for cell in CELLS:
    m = json.load(open(os.path.join(cell, "meta.json")))
    B = m["blocks"]
    fold = B["fold"]
    zt = np.load(os.path.join(cell, "predictions_oos.npz"))
    zc = np.load(os.path.join(cell, "predictions_cal.npz"))
    scale, mean = float(zt["pred_scale"]), float(zt["pred_mean"])
    d_tr = block_bars(B["train"])
    f_tr = window_feats(d_tr, scale)
    out = dict(fold=fold)
    q = {k: np.percentile(v, [50, 90, 99, 100]) for k, v in f_tr.items()}
    out["train_q"] = {k: v.tolist() for k, v in q.items()}
    for bname, z in (("cal", zc), ("test", zt)):
        d = z["extra__anchor_bar"]
        f = window_feats(d, scale)
        o = {}
        for k in ("maxabs", "rv"):
            o[f"{k}_median_ratio_vs_train"] = float(np.median(f[k]) / q[k][0])
            o[f"{k}_frac_gt_train_p99"] = float((f[k] > q[k][2]).mean())
            o[f"{k}_frac_gt_train_max"] = float((f[k] > q[k][3]).mean())
        y = z["y"]
        lc = z["last_close"]
        for hi, h in enumerate(("h0", "h1", "h2")):
            yv, mk = labels(y[:, hi], lc)
            hz = H[hi]
            for pk in ("direction_prob", "direction_prob_calibrated"):
                p = z[f"{pk}__{h}"]
                loss = bce(p[mk], yv[mk])
                neff = mk.sum() // hz
                o[f"{h}_{pk}_bce"] = float(loss.mean())
                o[f"{h}_{pk}_bce_se"] = float(loss.std() / np.sqrt(neff))
            p = z[f"direction_prob__{h}"]
            lg = logit(p[mk])
            o[f"{h}_mean_abs_logit"] = float(np.abs(lg).mean())
            o[f"{h}_T_selffit"] = float(fit_T(lg, yv[mk]))
            o[f"{h}_bce_at_selfT"] = float(bce(1 / (1 + np.exp(-lg / o[f'{h}_T_selffit'])), yv[mk]).mean())
            o[f"{h}_base_rate"] = float(yv[mk].mean())
            o[f"{h}_bce_const_rate"] = float(bce(np.full(mk.sum(), yv[mk].mean()), yv[mk]).mean())
            o[f"{h}_mean_logit"] = float(lg.mean())
            # variance head
            v = z[f"variance_scaled__{h}"]
            ys = (y[:, hi] - mean) / scale
            mus = (z[f"delta_raw__{h}"] - mean) / scale
            r2 = (ys - mus) ** 2
            o[f"{h}_mean_z2"] = float((r2 / v).mean())
            o[f"{h}_ratio_Er2_Ev"] = float(r2.mean() / v.mean())
            o[f"{h}_mean_y2_over_v"] = float((ys ** 2 / v).mean())
            o[f"{h}_median_z2"] = float(np.median(r2 / v))
            # block bootstrap SE for E[r2]/E[v] (1-day blocks)
            n = len(v)
            blk = 1440
            k = int(np.ceil(n / blk))
            bs = []
            for _ in range(500):
                st = rng.integers(0, n - blk + 1, size=k)
                idx = (st[:, None] + np.arange(blk)).ravel()[:n]
                bs.append(r2[idx].mean() / v[idx].mean())
            o[f"{h}_ratio_Er2_Ev_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            # slope of log v on log rv (scale-equivariant variance head would give ~2)
            sl = stats.linregress(np.log(f["rv"] + 1e-9), np.log(v))
            o[f"{h}_slope_logv_logrv"] = float(sl.slope)
            sl2 = stats.linregress(np.log(f["rv"] + 1e-9), np.log(r2 + 1e-12))
            o[f"{h}_slope_logr2_logrv"] = float(sl2.slope)
            # by input-scale bin (rv relative to train quantiles)
            edges = [-np.inf, q["rv"][0], q["rv"][1], q["rv"][2], np.inf]
            bins = np.digitize(f["rv"], edges[1:-1])
            tab = []
            for b in range(4):
                sel = bins == b
                smk = sel & mk
                if smk.sum() < 200:
                    tab.append(None)
                    continue
                lb = bce(p[smk], yv[smk])
                tab.append(dict(n=int(sel.sum()), frac=float(sel.mean()),
                                bce=float(lb.mean()), bce_se=float(lb.std() / np.sqrt(max(1, smk.sum() // hz))),
                                mean_abs_logit=float(np.abs(logit(p[smk])).mean()),
                                Er2_Ev=float(r2[sel].mean() / v[sel].mean()),
                                mean_z2=float((r2[sel] / v[sel]).mean())))
            o[f"{h}_bins_by_rv_train_quantiles(<p50,p50-90,p90-99,>p99)"] = tab
        out[bname] = o
    res.append(out)
    print(f"fold {fold} done", flush=True)

json.dump(res, open(os.path.join(OUT, "s2_consequences.json"), "w"), indent=1)

for r in res:
    print(f"\n=== fold {r['fold']}  train rv quantiles(p50,p90,p99,max) {np.round(r['train_q']['rv'], 3)}  "
          f"maxabs {np.round(r['train_q']['maxabs'], 2)}")
    for b in ("cal", "test"):
        o = r[b]
        print(f" [{b}] rv median/train-median {o['rv_median_ratio_vs_train']:.2f}  frac>train p99 {o['rv_frac_gt_train_p99']:.3f}"
              f"  frac>train max {o['rv_frac_gt_train_max']:.3f} | maxabs med ratio {o['maxabs_median_ratio_vs_train']:.2f}"
              f" frac>p99 {o['maxabs_frac_gt_train_p99']:.3f} frac>max {o['maxabs_frac_gt_train_max']:.3f}")
        for h in ("h0", "h1", "h2"):
            print(f"   {h}: BCE raw {o[h+'_direction_prob_bce']:.4f}±{o[h+'_direction_prob_bce_se']:.4f} "
                  f"cal {o[h+'_direction_prob_calibrated_bce']:.4f}  |logit| {o[h+'_mean_abs_logit']:.3f} "
                  f"mean logit {o[h+'_mean_logit']:+.3f} base {o[h+'_base_rate']:.3f} selfT {o[h+'_T_selffit']:.2f} "
                  f"BCE@selfT {o[h+'_bce_at_selfT']:.4f} | E[r2]/E[v] {o[h+'_ratio_Er2_Ev']:.2f} "
                  f"CI {np.round(o[h+'_ratio_Er2_Ev_ci'], 2)} mean z2 {o[h+'_mean_z2']:.2f} y2/v {o[h+'_mean_y2_over_v']:.2f} "
                  f"med z2 {o[h+'_median_z2']:.3f} slope logv~logrv {o[h+'_slope_logv_logrv']:.2f} "
                  f"logr2~logrv {o[h+'_slope_logr2_logrv']:.2f}")
        tab = o["h1_bins_by_rv_train_quantiles(<p50,p50-90,p90-99,>p99)"]
        for i, t in enumerate(tab):
            if t:
                print(f"     h1 bin{i}: frac {t['frac']:.3f} BCE {t['bce']:.4f}±{t['bce_se']:.4f} |logit| {t['mean_abs_logit']:.3f}"
                      f" Er2/Ev {t['Er2_Ev']:.2f} mean z2 {t['mean_z2']:.2f}")
