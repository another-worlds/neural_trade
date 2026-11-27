"""Gate check on the TRAINED control__f-96 cell: indicator logits, meta_adjust and the forward
GRU kernel/bias from weights.h5; 2,048 train windows (same sample as gate_check.py). Also the
per-channel row norm of the trained vs initial GRU input kernel for the std>10 channels (does
training shrink the weights on the large channels?). CPU only."""
import json
import os

import h5py
import numpy as np

import neural_trade  # noqa: F401
import tensorflow as tf
import yaml

from neural_trade.core.config import Config
from neural_trade.data.processor import DataProcessor
from neural_trade.data.plan import make_plan
from neural_trade.data.scaling import WindowNormalizer, fit_target_scaler
from neural_trade.data.windowing import (frame_series, make_multichannel_windows,
                                         make_sequences_with_extended_trends)
from neural_trade.models.registry import Models
from neural_trade.utils.seeding import seed_everything, set_arithmetic_rewrite

OUT = os.path.dirname(os.path.abspath(__file__))
CELL = ("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/"
        "20261006T075146Z-61014d0-d9a2d6d3-control__f-96__s0")
H5 = os.path.join(CELL, "weights.h5")
raw = yaml.safe_load(open(os.path.join(CELL, "config.yaml"), encoding="utf-8"))
raw["CSV_PATH"] = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
cfg = Config.from_dict(raw)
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
itr = np.sort(np.random.default_rng(12345).choice(len(Xtr), 2048, replace=False))

tf.keras.backend.clear_session()
seed_everything(0)
set_arithmetic_rewrite(cfg)
m = Models.build(cfg.MODEL_NAME, cfg)
bi = [l for l in m.layers if isinstance(l, tf.keras.layers.Bidirectional)][0]
W0 = bi.forward_layer.weights[0].numpy().astype(np.float64)
with h5py.File(H5, "r") as h:
    li = m.get_layer("learnable_indicators")
    g = h["learnable_indicators"]["learnable_indicators"]
    for v in li.weights:
        v.assign(np.array(g[v.name.split("/")[-1]]))
    mg = h["meta_adjust"]["meta_adjust"]
    m.get_layer("meta_adjust").set_weights([np.array(mg["kernel:0"]), np.array(mg["bias:0"])])
    fg = h["bidirectional"]["bidirectional"]["forward_gru"]["gru_cell_1"]
    W = np.array(fg["kernel:0"]).astype(np.float64)
    b = np.array(fg["bias:0"]).astype(np.float64)[0]
sub = tf.keras.Model(m.input, m.get_layer("learnable_indicators").output)
A = sub.predict(Xtr[itr], batch_size=512, verbose=0).astype(np.float64)
C = A.shape[-1]
flat = A.reshape(-1, C)
sd = flat.std(0)
big = sd > 10
U = W.shape[1] // 3
pre = flat @ W + b
res = {"sat_abs_gt3": {k: float((np.abs(pre[:, s]) > 3).mean())
                       for k, s in (("z", slice(0, U)), ("r", slice(U, 2 * U)), ("h", slice(2 * U, 3 * U)))},
       "pre_std_median": float(np.median(pre.std(0))),
       "var_share_std_gt10_channels": float(((flat[:, big] - flat[:, big].mean(0)) @ W[big]).var(0).sum()
                                            / ((flat - flat.mean(0)) @ W).var(0).sum()),
       "row_norm_big_trained_over_init_median": float(np.median(np.linalg.norm(W[big], axis=1)
                                                                / np.linalg.norm(W0[big], axis=1))),
       "row_norm_small_trained_over_init_median": float(np.median(np.linalg.norm(W[~big], axis=1)
                                                                  / np.linalg.norm(W0[~big], axis=1))),
       "kernel_trained_vs_init_rel_change": float(np.linalg.norm(W - W0) / np.linalg.norm(W0))}
print(json.dumps(res, indent=1), flush=True)
json.dump(res, open(os.path.join(OUT, "gate_check_trained.json"), "w"), indent=1)
print("done")
