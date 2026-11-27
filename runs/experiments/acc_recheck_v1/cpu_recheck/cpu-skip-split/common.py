"""Shared helpers for the skip-split analysis (CPU only, read-only on the repo)."""
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import h5py

MAIN = Path("D:/Разобрать/nt/neural_trade")
WT = Path("D:/Разобрать/nt/nt_wt_104ab")
CSV_BIN = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
CSV_LONG = str(MAIN / "Bitcoin_BTCUSDT.csv")
SKIP_LAGS = (1, 5, 10, 15, 20, 30)
H = ["h0", "h1", "h2"]
SERIES = ["open", "high", "low", "close", "volume"]


def binance_cells():
    out = []
    for fold in range(-10, 0):
        d = [x for x in glob.glob(str(MAIN / "runs/scenarios/acc_recheck_binance" / f"*control__f{fold}__s0*"))
             if (Path(x) / "result.json").exists()]
        assert len(d) == 1, (fold, d)
        out.append(dict(group="B", fold=fold, seed=0, dir=Path(d[0]), csv=CSV_BIN))
    return out


def seed_cells():
    out = []
    for fold in range(-96, -91):
        for seed in (1, 2):
            d = [x for x in glob.glob(str(MAIN / "runs/scenarios/acc_recheck_seeds" / f"*control__f{fold}__s{seed}-*"))
                 if (Path(x) / "result.json").exists()]
            assert len(d) == 1, (fold, seed, d)
            out.append(dict(group="S", fold=fold, seed=seed, dir=Path(d[0]), csv=CSV_LONG))
        d = glob.glob(str(WT / "runs/scenarios/capacity_v1" / f"*control__f{fold}__s0"))
        assert len(d) == 1, (fold, d)
        out.append(dict(group="S", fold=fold, seed=0, dir=Path(d[0]), csv=CSV_LONG))
    return out


_CSV = {}


def load_csv(path):
    if path not in _CSV:
        df = pd.read_csv(path, usecols=["timestamp"] + SERIES)
        _CSV[path] = df
    return _CSV[path]


def skip_kernels(cell_dir):
    kern = {}
    with h5py.File(os.path.join(cell_dir, "weights.h5"), "r") as h:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and "_skip" in name and "kernel" in name:
                kern.setdefault(name.split("/")[-2], np.array(obj).reshape(-1).astype(np.float64))
        h.visititems(visit)
    return {h: kern["direction_%s_skip" % h] for h in H}


def align_anchors(df, z):
    """Row index of each anchor (decision bar) in the CSV, checked against last_close."""
    a = np.asarray(z["extra__anchor_bar"], int)
    close32 = df["close"].to_numpy(np.float32)
    lc = np.asarray(z["last_close"])
    if np.max(np.abs(close32[a].astype(np.float64) - lc)) > 1e-6 * np.max(lc):
        ts = pd.to_datetime(df["timestamp"]).to_numpy()
        at = pd.to_datetime(z["extra__anchor_timestamp"]).to_numpy()
        a = np.searchsorted(ts, at)
        assert np.max(np.abs(close32[a].astype(np.float64) - lc)) <= 1e-6 * np.max(lc), "cannot align anchors"
    return a


def window_features(df, a, scale):
    """The model's _trailing_return_features on the close channel ((close - last_close) / scale, float32)."""
    close32 = df["close"].to_numpy(np.float32)
    W = close32[a[:, None] + np.arange(-59, 1)]
    lc = close32[a]
    Xn = ((W - lc[:, None]) / np.float32(scale)).astype(np.float32)
    last = Xn[:, -1:]
    cols = [last - Xn[:, -1 - k:-k] for k in SKIP_LAGS] + [last - Xn[:, :1]]
    vol = np.std(Xn[:, 1:] - Xn[:, :-1], axis=1, ddof=0, keepdims=True)
    return np.concatenate(cols + [np.log(vol + np.float32(1e-6))], axis=1).astype(np.float64)


def model_windows(df, a, scale, vol_scale):
    arr = np.stack([df[s].to_numpy(np.float32) for s in SERIES], 1)
    X = arr[a[:, None] + np.arange(-59, 1)]  # [N, 60, 5]
    lc = arr[a, 3]
    out = np.empty(X.shape, np.float32)
    for j, s in enumerate(SERIES):
        if s == "volume":
            out[..., j] = X[..., j] / vol_scale
        else:
            out[..., j] = (X[..., j] - lc[:, None]) / scale
    return out


def train_vol_scale(df, cell_dir, a_oos):
    """Train-mean volume over the training windows (WindowNormalizer.fit), anchors mapped by the OOS offset."""
    b = json.load(open(Path(cell_dir) / "meta.json"))["blocks"]
    off = int(a_oos[0]) - int(b["test"]["start"])
    a_t = b["train"]["start"] + off + np.arange(b["train"]["n"])
    v = df["volume"].to_numpy(np.float32)
    Xv = v[a_t[:, None] + np.arange(-59, 1)]
    return float(np.mean(Xv)), off


def logit(p):
    p = np.asarray(p, np.float64)
    return np.log(p) - np.log1p(-p)
