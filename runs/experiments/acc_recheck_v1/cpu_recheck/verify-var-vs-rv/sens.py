"""Sensitivity of the rv reference to the rv definition and to where k is fitted (cal vs train)."""
import math
import os
import pickle

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

OUT = "D:/Разобрать/nt/acc_scratch/verify-var-vs-rv"
cells = pickle.load(open(os.path.join(OUT, "cells.pkl"), "rb"))
HS = {"h0": 10, "h1": 15, "h2": 20}
df = pd.read_csv("D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv", usecols=["close"])
lc = np.log(df["close"].to_numpy(float))
r = np.zeros_like(lc)
r[1:] = np.diff(lc)


def crps(y, mu, s):
    s = np.maximum(s, 1e-12)
    z = (y - mu) / s
    return s * (z * (2 * ndtr(z) - 1) + 2 * np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))


def fit_k(y, s0):
    f = lambda lk: float(np.mean(crps(y, 0.0, math.exp(lk) * s0)))
    return math.exp(minimize_scalar(f, bounds=(-4, 4), method="bounded").x)


def rvdef(a, kind):
    idx = a[:, None] + np.arange(-59, 1)[None, :]  # 60 returns ending at a
    R = r[idx]
    if kind == "rms60":
        return np.sqrt((R ** 2).mean(1))
    if kind == "std60":
        return R.std(1, ddof=1)
    if kind == "std59win":  # the 60-bar input window's 59 returns
        return R[:, 1:].std(1, ddof=1)
    raise ValueError


res = {}
for c in cells:
    if c["arm"] != "control":
        continue
    oos, cal, tr = c["oos"], c["cal"], c["train"]
    for j, (h, hs) in enumerate(HS.items()):
        y = oos["y"][:, j]
        L_c = crps(y, tr["y"][:, j].mean(), tr["y"][:, j].std()).mean()
        s_m = np.sqrt(np.maximum(oos[f"var_{h}"], 0)) * oos["pred_scale"]
        L_m = crps(y, oos[f"delta_{h}"], s_m).mean()
        for kind in ("rms60", "std60", "std59win"):
            for fb in ("cal", "train"):
                b = cal if fb == "cal" else tr
                s0b = rvdef(b["a"], kind) * math.sqrt(hs) * b["last_close"]
                k = fit_k(b["y"][:, j], s0b)
                L_r = crps(y, 0.0, k * rvdef(oos["a"], kind) * math.sqrt(hs) * oos["last_close"]).mean()
                res.setdefault((c["study"], kind, fb, h), []).append((1 - L_r / L_c, 1 - L_m / L_r))

for key in sorted(res):
    v = np.array(res[key])
    a, b = v[:, 0], v[:, 1]
    print(key, f"rv vs const {a.mean():+.4f} (se {a.std(ddof=1)/math.sqrt(len(a)):.4f})",
          f"model vs rv {b.mean():+.4f} (se {b.std(ddof=1)/math.sqrt(len(b)):.4f}) n_neg {(b<0).sum()}/{len(b)}")
