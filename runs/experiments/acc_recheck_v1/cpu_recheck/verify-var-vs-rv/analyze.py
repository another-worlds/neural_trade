"""Variance head vs a trailing-RV Gaussian and vs HAR, on stored capacity_v1 and loss_prune_v1 cells.

All references are fitted on the cal block (or train block) only; OOS = the dev 'test' block of each cell.
"""
import json
import math
import os
import pickle

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

OUT = "D:/Разобрать/nt/acc_scratch/verify-var-vs-rv"
cells = pickle.load(open(os.path.join(OUT, "cells.pkl"), "rb"))
HS = {"h0": 10, "h1": 15, "h2": 20}
SQ2PI = math.sqrt(2 * math.pi)
SQPI = math.sqrt(math.pi)


def crps(y, mu, s):
    s = np.maximum(s, 1e-12)
    z = (y - mu) / s
    return s * (z * (2 * ndtr(z) - 1) + 2 * np.exp(-0.5 * z ** 2) / SQ2PI - 1 / SQPI)


def fit_k(y, mu, s0):
    f = lambda lk: float(np.mean(crps(y, mu, math.exp(lk) * s0)))
    r = minimize_scalar(f, bounds=(-4, 4), method="bounded", options={"xatol": 1e-6})
    return math.exp(r.x)


def block_boot_mean(x, block, n_boot=1000, seed=0):
    """moving-block bootstrap SE of the mean of x."""
    rng = np.random.default_rng(seed)
    n = len(x)
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    m = x[idx].mean(1)
    return float(m.std(ddof=1))


def tstat(v):
    v = np.asarray(v, float)
    n = len(v)
    m, se = v.mean(), v.std(ddof=1) / math.sqrt(n)
    tc = stats.t.ppf(0.975, n - 1)
    return {"mean": float(m), "se": float(se), "ci": [float(m - tc * se), float(m + tc * se)], "n": n,
            "t": float(m / se) if se > 0 else float("nan"), "min": float(v.min()), "max": float(v.max()),
            "n_neg": int((v < 0).sum())}


rows = []
for c in cells:
    oos, cal, tr = c["oos"], c["cal"], c["train"]
    ps = oos["pred_scale"]
    for j, (h, hs) in enumerate(HS.items()):
        y, yc = oos["y"][:, j], cal["y"][:, j]
        # model as the scorer scores it: mu = served delta, sigma = sqrt(var_scaled) * pred_scale
        mu_m, s_m = oos[f"delta_{h}"], np.sqrt(np.maximum(oos[f"var_{h}"], 0)) * ps
        mu_mc, s_mc = cal[f"delta_{h}"], np.sqrt(np.maximum(cal[f"var_{h}"], 0)) * ps
        L_m = crps(y, mu_m, s_m)
        # const_var: training mean and std
        mu_c, s_c = tr["y"][:, j].mean(), tr["y"][:, j].std()
        L_c = crps(y, mu_c, s_c)
        # rv reference: mean 0, sigma = k * rv60 * sqrt(h) * price, rv60 = RMS of the trailing 60 1-min log returns
        rv60_o = np.sqrt(oos["rv60"] / 60.0)
        rv60_c = np.sqrt(cal["rv60"] / 60.0)
        s0_o = rv60_o * math.sqrt(hs) * oos["last_close"]
        s0_c = rv60_c * math.sqrt(hs) * cal["last_close"]
        k = fit_k(yc, 0.0, s0_c)
        L_r = crps(y, 0.0, k * s0_o)
        # fairness checks: the network's own sigma rescaled on cal; const_var rescaled on cal (sigma only)
        k_m = fit_k(yc, mu_mc, s_mc)
        L_mk = crps(y, mu_m, k_m * s_m)
        k_c = fit_k(yc, mu_c, np.full_like(yc, s_c))
        L_ck = crps(y, mu_c, k_c * s_c)
        # the rv reference with mean = served delta (same mean as the model)
        L_rmu = crps(y, mu_m, k * s0_o)
        blk = max(60, 2 * hs)
        d_mr = L_r - L_m  # >0 means model better than rv
        row = {
            "study": c["study"], "arm": c["arm"], "fold": c["fold"], "h": h,
            "rep_crps": c["reported"][h]["crps"], "my_crps": float(L_m.mean()),
            "rep_const": c["reported"][h]["const_crps"], "my_const": float(L_c.mean()),
            "rep_crpss": c["reported"][h]["crpss"], "my_crpss": float(1 - L_m.mean() / L_c.mean()),
            "k_rv": k, "rv_crps": float(L_r.mean()),
            "crpss_rv_vs_const": float(1 - L_r.mean() / L_c.mean()),
            "crpss_model_vs_rv": float(1 - L_m.mean() / L_r.mean()),
            "crpss_model_vs_rv_se_boot": block_boot_mean(d_mr, blk) / float(L_r.mean()),
            "k_model_cal": k_m, "crpss_modelk_vs_rv": float(1 - L_mk.mean() / L_r.mean()),
            "crpss_modelk_vs_const": float(1 - L_mk.mean() / L_c.mean()),
            "k_const_cal": k_c, "crpss_constk_vs_const": float(1 - L_ck.mean() / L_c.mean()),
            "crpss_model_vs_rvmu": float(1 - L_m.mean() / L_rmu.mean()),
            "n": len(y), "n_eff": len(y) // hs,
        }
        rows.append(row)

json.dump(rows, open(os.path.join(OUT, "crps_rows.json"), "w"), indent=1)

# reproduction of the reported numbers
err_crps = max(abs(r["my_crps"] - r["rep_crps"]) / r["rep_crps"] for r in rows)
err_const = max(abs(r["my_const"] - r["rep_const"]) / r["rep_const"] for r in rows)
err_crpss = max(abs(r["my_crpss"] - r["rep_crpss"]) for r in rows)
print(f"repro: max rel err model crps {err_crps:.2e}, const crps {err_const:.2e}, crpss abs {err_crpss:.2e}")

cap = [r for r in rows if r["study"] == "capacity_v1"]
print("\n== capacity_v1, per fold (rv ref does not depend on arm): CRPSS rv vs const")
for h in HS:
    v = [r["crpss_rv_vs_const"] for r in cap if r["arm"] == "control" and r["h"] == h]
    print(h, "folds", np.round(v, 4), tstat(v))
print("\n== loss_prune_v1 control: CRPSS rv vs const")
lpr = [r for r in rows if r["study"] == "loss_prune_v1"]
for h in HS:
    v = [r["crpss_rv_vs_const"] for r in lpr if r["h"] == h]
    print(h, np.round(v, 4), tstat(v))

print("\n== model vs rv CRPSS (negative = model worse), capacity_v1 per arm, paired t over 5 folds")
for arm in ("control", "gru_small", "linear_indicators"):
    for h in HS:
        rr = [r for r in cap if r["arm"] == arm and r["h"] == h]
        v = [r["crpss_model_vs_rv"] for r in rr]
        rep = [r["rep_crpss"] for r in rr]
        z = [r["crpss_model_vs_rv"] / r["crpss_model_vs_rv_se_boot"] for r in rr]
        print(f"{arm:18s} {h} vsRV {tstat(v)['mean']:+.4f} se {tstat(v)['se']:.4f} min {min(v):+.4f} max {max(v):+.4f}"
              f" | reported crpss mean {np.mean(rep):+.4f} | per-cell z {np.round(z, 1)}")
n_neg = sum(r["crpss_model_vs_rv"] < 0 for r in cap)
print(f"capacity_v1 cell-horizons with model worse than rv: {n_neg} / {len(cap)}")
n_neg_lp = sum(r["crpss_model_vs_rv"] < 0 for r in lpr)
print(f"loss_prune_v1 control cell-horizons model worse than rv: {n_neg_lp} / {len(lpr)}")
for h in HS:
    v = [r["crpss_model_vs_rv"] for r in lpr if r["h"] == h]
    print(" lp", h, tstat(v))

print("\n== fairness: the network sigma rescaled by a cal-fitted k (k_m), vs rv")
for arm in ("control", "gru_small", "linear_indicators"):
    for h in HS:
        rr = [r for r in cap if r["arm"] == arm and r["h"] == h]
        v = [r["crpss_modelk_vs_rv"] for r in rr]
        km = [r["k_model_cal"] for r in rr]
        print(f"{arm:18s} {h} modelk vs RV {tstat(v)['mean']:+.4f} se {tstat(v)['se']:.4f} n_neg {tstat(v)['n_neg']}/5 k_m {np.round(km, 3)}")
for h in HS:
    v = [r["crpss_modelk_vs_rv"] for r in lpr if r["h"] == h]
    print(" lp control", h, "modelk vs RV", tstat(v))
print("const_var rescaled on cal (gain vs raw const):")
for h in HS:
    v = [r["crpss_constk_vs_const"] for r in cap if r["arm"] == "control" and r["h"] == h]
    print(h, np.round(v, 4))
print("\n== rv reference with the model's served mean (instead of 0):")
for h in HS:
    v = [r["crpss_model_vs_rvmu"] for r in cap if r["arm"] == "control" and r["h"] == h]
    print(h, tstat(v))
