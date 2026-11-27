"""Third pass (verify-channel-scale): what the unnormalised channel scale does at the Bi-GRU's
input projection at initial weights (seeds 0, 1). For the forward GRU's input kernel W [C, 3U]
(z, r, h blocks), pre = x @ W + b over 2,048 fold -96 train windows: share of |pre| > 3 (sigmoid
> 0.95 or < 0.05; tanh beyond +-0.995), and the share of pre-activation variance carried by the
channels with std > 10. Repeated with every channel z-scored on the train sample (the
counterfactual a per-channel input normalisation would give). CPU only."""
import json
import os

import numpy as np

import neural_trade  # noqa: F401
import tensorflow as tf
import yaml

from neural_trade.core.config import Config
from neural_trade.data.processor import DataProcessor
from neural_trade.models.registry import Models
from neural_trade.utils.seeding import seed_everything, set_arithmetic_rewrite

OUT = os.path.dirname(os.path.abspath(__file__))
CELL = ("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/"
        "20261006T075146Z-61014d0-d9a2d6d3-control__f-96__s0")
raw = yaml.safe_load(open(os.path.join(CELL, "config.yaml"), encoding="utf-8"))
raw["CSV_PATH"] = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
cfg = Config.from_dict(raw)
from neural_trade.data.plan import make_plan
from neural_trade.data.scaling import WindowNormalizer, fit_target_scaler
from neural_trade.data.windowing import (frame_series, make_multichannel_windows,
                                         make_sequences_with_extended_trends)
dp = DataProcessor(cfg)
df, close = dp.load_and_prepare_data()
plan = make_plan(cfg, df)
f = plan.fold(-96)
anc = plan.anchors[f.train]
_X, ytr, lctr, _e = make_sequences_with_extended_trends(cfg, close, cfg.LOOKBACK, anchors=anc)
Xm = make_multichannel_windows(cfg, frame_series(cfg, df), cfg.LOOKBACK, anchors=anc)
del df, close, _X
tsc = fit_target_scaler(ytr)
norm = WindowNormalizer.fit("window_relative", Xm, tsc, input_series=list(cfg.INPUT_SERIES))
Xtr = norm.transform(Xm, lctr)
print("train", Xtr.shape, "target scale", float(tsc.scale_[0]), "vol_scale", norm.vol_scale, flush=True)
itr = np.sort(np.random.default_rng(12345).choice(len(Xtr), 2048, replace=False))
res = {}
for seed in (0, 1):
    tf.keras.backend.clear_session()
    seed_everything(seed)
    set_arithmetic_rewrite(cfg)
    m = Models.build(cfg.MODEL_NAME, cfg)
    sub = tf.keras.Model(m.input, m.get_layer("learnable_indicators").output)
    A = sub.predict(Xtr[itr], batch_size=512, verbose=0).astype(np.float64)  # [N, L, C]
    bi = [l for l in m.layers if isinstance(l, tf.keras.layers.Bidirectional)][0]
    W, Uk, b = [w.numpy().astype(np.float64) for w in bi.forward_layer.weights]
    b_in = b[0] if b.ndim == 2 else b  # reset_after=True: bias [2, 3U], input bias row 0
    U = W.shape[1] // 3
    C = A.shape[-1]
    flat = A.reshape(-1, C)
    sd = flat.std(0)
    big = sd > 10

    def sat(X):
        pre = X @ W + b_in
        blocks = {"z": pre[:, :U], "r": pre[:, U:2 * U], "h": pre[:, 2 * U:]}
        out = {k: float((np.abs(v) > 3).mean()) for k, v in blocks.items()}
        out["pre_std_median"] = float(np.median(pre.std(0)))
        # variance share of the big-std channels in the input projection
        vb = ((X[:, big] - X[:, big].mean(0)) @ W[big]).var(0).sum()
        vall = ((X - X.mean(0)) @ W).var(0).sum()
        out["var_share_std_gt10_channels"] = float(vb / vall)
        return out

    z = (flat - flat.mean(0)) / (sd + 1e-8)
    res[f"s{seed}"] = {"n_std_gt10": int(big.sum()), "kernel_shape": list(W.shape),
                       "raw": sat(flat), "zscored": sat(z)}
    print(seed, json.dumps(res[f"s{seed}"]), flush=True)
json.dump(res, open(os.path.join(OUT, "gate_check.json"), "w"), indent=1)
print("done")
