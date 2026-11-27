"""BCE - ln2 of the stored raw P(up) on all windows vs on windows whose scaled input volatility is inside the
training range (rv <= train p90 / p99); paired t over the 5 folds; share of the excess from rv > train p99."""
import glob
import json
import os

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

CSV = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
CELLS = sorted(glob.glob("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/*control__f-9*__s0"))
OUT = "D:/Разобрать/nt/acc_scratch/verify-dollar-scale"
L, DB, LN2, H = 60, 5e-4, np.log(2.0), (10, 15, 20)
df = pd.read_csv(CSV, usecols=["timestamp", "close"])
ts = pd.to_datetime(df["timestamp"]).values
close = df["close"].to_numpy(np.float64)
del df
pos = pd.Series(np.arange(len(ts)), index=ts)


def rv(d, s):
    W = sliding_window_view(close[d[0] - L + 1: d[-1] + 1], L)
    return np.diff(W, axis=1).std(1) / s


def bce(p, yv):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(yv * np.log(p) + (1 - yv) * np.log(1 - p))


rows = []
for cell in CELLS:
    B = json.load(open(os.path.join(cell, "meta.json")))["blocks"]
    zt = np.load(os.path.join(cell, "predictions_oos.npz"))
    zc = np.load(os.path.join(cell, "predictions_cal.npz"))
    s = float(zt["pred_scale"])
    a = int(pos[np.datetime64(B["train"]["first_timestamp"])])
    z = int(pos[np.datetime64(B["train"]["last_timestamp"])])
    q90, q99 = np.percentile(rv(np.arange(a, z + 1), s), [90, 99])
    r = dict(fold=B["fold"])
    for bn, zz in (("cal", zc), ("test", zt)):
        v = rv(zz["extra__anchor_bar"], s)
        for hi, h in enumerate(("h0", "h1", "h2")):
            ret = zz["y"][:, hi] / zz["last_close"]
            mk = np.abs(ret) > DB
            yv = (ret > DB).astype(float)
            loss = bce(zz[f"direction_prob__{h}"], yv)
            for tag, sel in (("all", mk), ("le_p90", mk & (v <= q90)), ("le_p99", mk & (v <= q99))):
                lsel = loss[sel]
                r[f"{bn}_{h}_{tag}_excess"] = float(lsel.mean() - LN2)
                r[f"{bn}_{h}_{tag}_se"] = float(lsel.std() / np.sqrt(max(1, sel.sum() // H[hi])))
                r[f"{bn}_{h}_{tag}_share"] = float(sel.sum() / mk.sum())
            hi_sel = mk & (v > q99)
            r[f"{bn}_{h}_excess_share_from_gt_p99"] = float((loss[hi_sel] - LN2).sum() / (loss[mk] - LN2).sum())
    rows.append(r)

json.dump(rows, open(os.path.join(OUT, "s5_inrange.json"), "w"), indent=1)
for bn in ("cal", "test"):
    for h in ("h0", "h1", "h2"):
        for tag in ("all", "le_p90", "le_p99"):
            ex = np.array([r[f"{bn}_{h}_{tag}_excess"] for r in rows])
            se = np.array([r[f"{bn}_{h}_{tag}_se"] for r in rows])
            sh = np.array([r[f"{bn}_{h}_{tag}_share"] for r in rows])
            t = stats.ttest_1samp(ex, 0.0)
            print(f"{bn} {h} {tag:7s}: BCE-ln2 per fold {np.round(ex, 4)} (+-{np.round(se, 4)}) share {np.round(sh, 2)} "
                  f"mean {ex.mean():+.4f} t={t.statistic:.2f} p={t.pvalue:.4f}")
        fr = [r[f"{bn}_{h}_excess_share_from_gt_p99"] for r in rows]
        print(f"   {bn} {h} share of BCE excess from rv > train p99: {np.round(fr, 2)}")
