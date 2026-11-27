"""Counterfactual: run the stored control weights (CPU) on the cal and test blocks with
(a) the stored train scale (must reproduce the stored predictions) and
(b) the scale multiplied by k = block h1 dollar std / train h1 dollar std, so the inputs are back at
    training magnitude (an oracle diagnostic: does matching the scale remove the BCE excess and the
    variance under-dispersion?).
Usage: python s3_counterfactual.py <fold> ; PYTHONPATH must point at the worktree src of the run."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import neural_trade  # noqa: F401  (before tensorflow)
import tensorflow as tf  # noqa: E402
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.registries.models import Models  # noqa: E402
from neural_trade.core.postprocess import heads_to_predictions  # noqa: E402

FOLD = int(sys.argv[1])
CSV = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
OUT = "D:/Разобрать/nt/acc_scratch/verify-dollar-scale"
cell = glob.glob(f"D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/*control__f{FOLD}__s0")[0]
L = 60
DB = 5.0 / 1e4
H = (10, 15, 20)

df = pd.read_csv(CSV, usecols=["timestamp", "open", "high", "low", "close", "volume"])
ts = pd.to_datetime(df["timestamp"]).values
ohlcv = df[["open", "high", "low", "close", "volume"]].to_numpy(np.float64)
del df
pos = pd.Series(np.arange(len(ts)), index=ts)
close = ohlcv[:, 3]

m = json.load(open(os.path.join(cell, "meta.json")))
B = m["blocks"]
zt = np.load(os.path.join(cell, "predictions_oos.npz"))
zc = np.load(os.path.join(cell, "predictions_cal.npz"))
scale, mean = float(zt["pred_scale"]), float(zt["pred_mean"])

a = int(pos[np.datetime64(B["train"]["first_timestamp"])])
z = int(pos[np.datetime64(B["train"]["last_timestamp"])])
d_tr = np.arange(a, z + 1)
vol_scale = float(sliding_window_view(ohlcv[d_tr[0] - L + 1: d_tr[-1] + 1, 4], L).mean())
y_tr_h1 = close[d_tr + 15] - close[d_tr]

cfg = Config.from_yaml(os.path.join(cell, "config.yaml"))
model = Models.build(cfg.MODEL_NAME, cfg)
model.load_weights(os.path.join(cell, "weights.h5"), by_name=True)


def windows(d):
    W = sliding_window_view(ohlcv[d[0] - L + 1: d[-1] + 1], L, axis=0)  # [N, 5, L]
    W = np.transpose(W, (0, 2, 1)).astype(np.float32)
    assert len(W) == len(d)
    return W


def norm(W, s):
    out = np.empty_like(W)
    lc = W[:, -1:, 3]
    out[..., :4] = (W[..., :4] - lc[..., None]) / s
    out[..., 4] = W[..., 4] / vol_scale
    return out


def predict(X, s):
    heads = model.predict(X, batch_size=1024, verbose=0)
    return heads_to_predictions(heads, len(X), s, mean, cfg)


def bce(p, yv):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(yv * np.log(p) + (1 - yv) * np.log(1 - p))


res = dict(fold=FOLD, vol_scale=vol_scale, scale=scale)
for bname, zz in (("cal", zc), ("test", zt)):
    d = zz["extra__anchor_bar"]
    W = windows(d)
    y = zz["y"]
    lc = zz["last_close"]
    k = float((y[:, 1]).std() / y_tr_h1.std())
    o = dict(k=k)
    # (a) reproduce
    pa = predict(norm(W, scale), scale)
    o["repro_maxdiff_prob_h1"] = float(np.abs(pa["direction_prob"]["h1"] - zz["direction_prob__h1"]).max())
    o["repro_maxdiff_var_h1"] = float(np.abs(pa["variance"]["h1"] - zz["variance_scaled__h1"]).max())
    o["repro_maxdiff_delta_h1"] = float(np.abs(pa["delta"]["h1"] - zz["delta_raw__h1"]).max())
    # (b) inputs rescaled to training magnitude
    pb = predict(norm(W, scale * k), scale * k)
    for tag, pr, s in (("orig", pa, scale), ("matched", pb, scale * k)):
        for hi, h in enumerate(("h0", "h1", "h2")):
            ret = y[:, hi] / lc
            mk = np.abs(ret) > DB
            yv = (ret > DB).astype(float)
            p = pr["direction_prob"][h]
            loss = bce(p[mk], yv[mk])
            o[f"{tag}_{h}_bce"] = float(loss.mean())
            o[f"{tag}_{h}_bce_se"] = float(loss.std() / np.sqrt(mk.sum() // H[hi]))
            lg = np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
            o[f"{tag}_{h}_mean_abs_logit"] = float(np.abs(lg[mk]).mean())
            v_usd = pr["variance"][h] * s ** 2
            r2 = (y[:, hi] - pr["delta"][h]) ** 2
            o[f"{tag}_{h}_Er2_Ev"] = float(r2.mean() / v_usd.mean())
            o[f"{tag}_{h}_mean_z2"] = float((r2 / v_usd).mean())
            o[f"{tag}_{h}_mean_sigma_usd"] = float(np.sqrt(v_usd).mean())
    # paired per-day difference of h1 BCE, matched - orig (n_eff by days)
    ret = y[:, 1] / lc
    mk = np.abs(ret) > DB
    yv = (ret > DB).astype(float)
    dl = bce(pb["direction_prob"]["h1"], yv) - bce(pa["direction_prob"]["h1"], yv)
    dl = np.where(mk, dl, np.nan)
    days = np.arange(len(dl)) // 1440
    per_day = np.array([np.nanmean(dl[days == i]) for i in np.unique(days)])
    o["h1_bce_matched_minus_orig_mean"] = float(np.nanmean(dl))
    o["h1_bce_matched_minus_orig_day_se"] = float(per_day.std(ddof=1) / np.sqrt(len(per_day)))
    res[bname] = o

json.dump(res, open(os.path.join(OUT, f"s3_counterfactual_f{FOLD}.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
