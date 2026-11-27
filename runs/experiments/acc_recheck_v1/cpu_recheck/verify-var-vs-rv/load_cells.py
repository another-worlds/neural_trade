"""Build per-cell arrays (OOS + cal + reconstructed train) with trailing-RV features from the long CSV.

Writes cells.pkl: list of dicts with everything the analysis needs. Read-only on the repo.
"""
import glob
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = "D:/Разобрать/nt"
OUT = os.path.join(ROOT, "acc_scratch", "verify-var-vs-rv")
CSV = os.path.join(ROOT, "neural_trade", "Bitcoin_BTCUSDT.csv")

cap = sorted(glob.glob(os.path.join(ROOT, "nt_wt_104ab/runs/scenarios/capacity_v1/*__s0")))
lp = sorted(glob.glob(os.path.join(ROOT, "neural_trade/runs/scenarios/loss_prune_v1/*control__f-*__s0")))
cells = [(p, "capacity_v1") for p in cap] + [(p, "loss_prune_v1") for p in lp]
cells = [(p, s) for p, s in cells if os.path.exists(os.path.join(p, "predictions_oos.npz"))]
print("cells:", len(cells))

df = pd.read_csv(CSV, usecols=["timestamp", "close"])
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.dropna(subset=["timestamp"]).sort_values("timestamp", kind="stable").drop_duplicates("timestamp", keep="last")
df = df.dropna(subset=["close"]).reset_index(drop=True)
print("rows", len(df))
close = df["close"].to_numpy(float)
hour = df["timestamp"].dt.hour.to_numpy()
ts = df["timestamp"].to_numpy()
lc = np.log(close)
r = np.empty_like(lc)
r[0] = 0.0
r[1:] = np.diff(lc)
S = np.cumsum(r ** 2)  # S[i] = sum_{j<=i} r_j^2


def trail_rv(a, W):
    """sum of squared 1-min log returns over the W returns ending at bar a (r[a-W+1..a])."""
    return S[a] - S[a - W]


def fut_rv(a, h):
    return S[a + h] - S[a]


HSTEPS = (10, 15, 20)
LAST_ALLOWED = np.datetime64("2025-07-20T23:59:00")
out = []
for path, study in cells:
    name = os.path.basename(path)
    meta = json.load(open(os.path.join(path, "meta.json")))
    res = json.load(open(os.path.join(path, "result.json")))["scores"]
    rec = {"path": path, "study": study, "name": name, "arm": meta["engine"]["configuration"],
           "fold": meta["engine"]["fold"], "blocks": meta["blocks"], "reported": {}}
    for h in ("h0", "h1", "h2"):
        rec["reported"][h] = {k.split("/")[-1]: res.get(f"{h}/variance/{k}") for k in
                              ("crps", "crpss", "corr_var_err2_spearman")}
        rec["reported"][h]["const_crps"] = res.get(f"baseline/const_var/{h}/variance/crps")
    seq_off = {}
    for blk in ("oos", "cal"):
        d = np.load(os.path.join(path, f"predictions_{blk}.npz"), allow_pickle=True)
        a = d["extra__anchor_bar"].astype(np.int64)
        seq = d["extra__sequence_index"].astype(np.int64)
        off = a - seq
        seq_off[blk] = (int(off.min()), int(off.max()))
        assert np.all(close[a] == d["last_close"]), (name, blk, "last_close mismatch")
        y = d["y"]
        for j, h in enumerate(HSTEPS):
            dy = close[a + h] - close[a]
            assert np.allclose(dy, y[:, j], atol=1e-6), (name, blk, h, np.abs(dy - y[:, j]).max())
        assert ts[a + 20].max() <= LAST_ALLOWED
        b = {"a": a, "y": y, "last_close": d["last_close"], "pred_scale": float(d["pred_scale"]),
             "hour": hour[a]}
        for h in ("h0", "h1", "h2"):
            b[f"delta_{h}"] = d[f"delta__{h}"]
            b[f"var_{h}"] = d[f"variance_scaled__{h}"]
        for W in (15, 60, 240, 1440):
            b[f"rv{W}"] = trail_rv(a, W)
        for j, h in enumerate(HSTEPS):
            b[f"frv{h}"] = fut_rv(a, h)
        rec[blk] = b
    rec["seq_off"] = seq_off
    # reconstruct the training block: sequence indices blocks.train.start..stop, anchors = seq + offset
    o0, o1 = seq_off["oos"]
    c0, c1 = seq_off["cal"]
    if o0 == o1 == c0 == c1:
        tr = meta["blocks"]["train"]
        a_tr = np.arange(tr["start"], tr["stop"], dtype=np.int64) + o0
        y_tr = np.stack([close[a_tr + h] - close[a_tr] for h in HSTEPS], 1)
        assert str(ts[a_tr[0]])[:16] == tr["first_timestamp"][:16], (ts[a_tr[0]], tr["first_timestamp"])
        assert str(ts[a_tr[-1]])[:16] == tr["last_timestamp"][:16], (ts[a_tr[-1]], tr["last_timestamp"])
        b = {"a": a_tr, "y": y_tr, "last_close": close[a_tr], "hour": hour[a_tr]}
        for W in (15, 60, 240, 1440):
            b[f"rv{W}"] = trail_rv(a_tr, W)
        for h in HSTEPS:
            b[f"frv{h}"] = fut_rv(a_tr, h)
        rec["train"] = b
    else:
        print("non-constant offset", name, seq_off)
        rec["train"] = None
    rec["oos_ts"] = (str(ts[rec["oos"]["a"][0]]), str(ts[rec["oos"]["a"][-1]]))
    print(study, name, rec["oos_ts"], seq_off)
    out.append(rec)

pickle.dump(out, open(os.path.join(OUT, "cells.pkl"), "wb"))
print("wrote", len(out))
