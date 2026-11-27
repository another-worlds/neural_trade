"""HAR forecast (log RV over 15/60/240/1440 + hour of day) vs the network's variance head:
Spearman with the realised move |y| (and with the scorer's err2 = (y - served delta)^2) on the OOS block.
HAR fitted by OLS on the cal block (primary) and on the train block (robustness), target log future RV over h.
Also an rv60-only ranking (no fit at all) as the most trivial reference.
"""
import json
import math
import os
import pickle

import numpy as np
from scipy import stats

OUT = "D:/Разобрать/nt/acc_scratch/verify-var-vs-rv"
cells = pickle.load(open(os.path.join(OUT, "cells.pkl"), "rb"))
HS = {"h0": 10, "h1": 15, "h2": 20}
EPS = 1e-12


def feats(b, hour_mode="dummy"):
    X = [np.log(b[f"rv{W}"] / W + EPS) for W in (15, 60, 240, 1440)]
    X = np.stack(X, 1)
    if hour_mode == "dummy":
        H = np.zeros((len(X), 23))
        hh = b["hour"]
        for k in range(1, 24):
            H[:, k - 1] = (hh == k)
    else:
        H = np.stack([np.sin(2 * np.pi * b["hour"] / 24), np.cos(2 * np.pi * b["hour"] / 24)], 1)
    return np.column_stack([np.ones(len(X)), X, H])


def fit_ols(X, t):
    beta, *_ = np.linalg.lstsq(X, t, rcond=None)
    return beta


def spear(a, b):
    return float(stats.spearmanr(a, b).correlation)


def boot_spear_diff(s_net, s_har, target, block, n_boot=300, seed=0):
    rng = np.random.default_rng(seed)
    n = len(target)
    nb = int(math.ceil(n / block))
    out = []
    for _ in range(n_boot):
        st = rng.integers(0, n - block + 1, size=nb)
        idx = (st[:, None] + np.arange(block)).ravel()[:n]
        out.append(spear(s_net[idx], target[idx]) - spear(s_har[idx], target[idx]))
    return float(np.std(out, ddof=1))


def tstat(v):
    v = np.asarray(v, float)
    n = len(v)
    m, se = v.mean(), v.std(ddof=1) / math.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    return f"mean {m:+.4f} se {se:.4f} 95% CI [{m - tc * se:+.4f}, {m + tc * se:+.4f}] n={n} min {v.min():+.4f} max {v.max():+.4f} n_neg {(v < 0).sum()}"


rows = []
for c in cells:
    if c["arm"] != "control":
        continue
    oos, cal, tr = c["oos"], c["cal"], c["train"]
    for j, (h, hs) in enumerate(HS.items()):
        y = oos["y"][:, j]
        s_net = np.sqrt(np.maximum(oos[f"var_{h}"], 0))
        mu = oos[f"delta_{h}"]
        absy = np.abs(y)
        err2 = (y - mu) ** 2
        res = {"study": c["study"], "fold": c["fold"], "h": h, "n": len(y), "n_eff": len(y) // hs}
        res["rep_spear_err2"] = c["reported"][h]["corr_var_err2_spearman"]
        res["net_absy"] = spear(s_net, absy)
        res["net_err2"] = spear(s_net, err2)
        for fit_blk in ("cal", "train"):
            for hm in ("dummy", "sincos"):
                for tgt in ("frv", "logabsy"):
                    b = cal if fit_blk == "cal" else tr
                    X = feats(b, hm)
                    t = np.log(b[f"frv{hs}"] + EPS) if tgt == "frv" else np.log(np.abs(b["y"][:, j]) + 1.0)
                    beta = fit_ols(X, t)
                    f = feats(oos, hm) @ beta
                    res[f"har_{fit_blk}_{hm}_{tgt}_absy"] = spear(f, absy)
                    res[f"har_{fit_blk}_{hm}_{tgt}_err2"] = spear(f, err2)
                    if fit_blk == "cal" and hm == "dummy" and tgt == "frv":
                        f_primary = f
        res["rv60_absy"] = spear(oos["rv60"], absy)
        res["rv1440_absy"] = spear(oos["rv1440"], absy)
        res["diff_primary"] = res["net_absy"] - res["har_cal_dummy_frv_absy"]
        res["diff_primary_se_boot"] = boot_spear_diff(s_net, f_primary, absy, max(60, 2 * hs))
        rows.append(res)
        print(c["study"], c["fold"], h, f"net {res['net_absy']:+.4f} (err2 {res['net_err2']:+.4f}, rep {res['rep_spear_err2']:+.4f})"
              f" HAR {res['har_cal_dummy_frv_absy']:+.4f} rv60 {res['rv60_absy']:+.4f}  diff {res['diff_primary']:+.4f}"
              f" (boot se {res['diff_primary_se_boot']:.4f})", flush=True)

json.dump(rows, open(os.path.join(OUT, "har_rows.json"), "w"), indent=1)

print("\n== net - HAR Spearman with |y|, over the 10 control cells (5 capacity_v1 + 5 loss_prune_v1)")
variants = [k[:-5] for k in rows[0] if k.startswith("har_") and k.endswith("_absy")]
for h in HS:
    rr = [r for r in rows if r["h"] == h]
    print(h, "primary (cal fit, hour dummies, target log fut RV):", tstat([r["diff_primary"] for r in rr]))
    for v in variants:
        print("   ", v, tstat([r["net_absy"] - r[v + "_absy"] for r in rr]))
    print("    vs rv60 rank only:", tstat([r["net_absy"] - r["rv60_absy"] for r in rr]))
    print("    err2 target (cal dummy frv):", tstat([r["net_err2"] - r["har_cal_dummy_frv_err2"] for r in rr]))
    for st in ("capacity_v1", "loss_prune_v1"):
        print("    ", st, tstat([r["diff_primary"] for r in rr if r["study"] == st]))
print("cells where net < HAR (primary):", sum(r["diff_primary"] < 0 for r in rows), "/", len(rows))
print("cells where net < HAR in every variant:",
      sum(all(r["net_absy"] < r[v + "_absy"] for v in variants) for r in rows), "/", len(rows))
print("per-cell |z| < 2 (primary):", sum(abs(r["diff_primary"] / r["diff_primary_se_boot"]) < 2 for r in rows))
