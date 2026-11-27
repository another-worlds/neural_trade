"""Distribution of |CPU re-prediction - stored prediction| on fold -96 test (is the reproduction faithful?)."""
import glob
import json
import os

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.registries.models import Models
from neural_trade.core.postprocess import heads_to_predictions

CSV = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
cell = glob.glob("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/*control__f-96__s0")[0]
L = 60
df = pd.read_csv(CSV, usecols=["timestamp", "open", "high", "low", "close", "volume"])
ts = pd.to_datetime(df["timestamp"]).values
ohlcv = df[["open", "high", "low", "close", "volume"]].to_numpy(np.float64)
del df
pos = pd.Series(np.arange(len(ts)), index=ts)
m = json.load(open(os.path.join(cell, "meta.json")))
B = m["blocks"]
zt = np.load(os.path.join(cell, "predictions_oos.npz"))
scale, mean = float(zt["pred_scale"]), float(zt["pred_mean"])
a = int(pos[np.datetime64(B["train"]["first_timestamp"])])
z = int(pos[np.datetime64(B["train"]["last_timestamp"])])
Wtr = sliding_window_view(ohlcv[a - L + 1: z + 1, 4].astype(np.float32), L)
vs64 = float(Wtr.astype(np.float64).mean())
vs32 = float(np.mean(Wtr))
print("vol_scale f64", vs64, "f32", vs32)
cfg = Config.from_yaml(os.path.join(cell, "config.yaml"))
model = Models.build(cfg.MODEL_NAME, cfg)
model.load_weights(os.path.join(cell, "weights.h5"), by_name=True)
d = zt["extra__anchor_bar"][:3000]
W = np.transpose(sliding_window_view(ohlcv[d[0] - L + 1: d[-1] + 1], L, axis=0), (0, 2, 1)).astype(np.float32)
for vs in (vs64,):
    X = np.empty_like(W)
    lc = W[:, -1:, 3]
    X[..., :4] = (W[..., :4] - lc[..., None]) / np.float32(scale)
    X[..., 4] = W[..., 4] / np.float32(vs)
    for bs in (1024, 3000):
        pr = heads_to_predictions(model.predict(X, batch_size=bs, verbose=0), len(X), scale, mean, cfg)
        dp = np.abs(pr["direction_prob"]["h1"] - zt["direction_prob__h1"][:3000])
        dv = np.abs(pr["variance"]["h1"] - zt["variance_scaled__h1"][:3000])
        print("bs", bs, "prob diff quantiles 50/90/99/max", np.round(np.percentile(dp, [50, 90, 99, 100]), 6),
              "frac>1e-3", (dp > 1e-3).mean(), "var diff q", np.round(np.percentile(dv, [50, 90, 99, 100]), 6))
        print("  argmax rows", np.argsort(-dp)[:10])
