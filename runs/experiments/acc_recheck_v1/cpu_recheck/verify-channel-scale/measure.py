"""Independent check of the channel-scale claim (verify-channel-scale).

Rebuilds fold -96 of capacity_v1's control cell from its own config.yaml, builds gru_attention
at initial weights (seed 0 and 1) and at the trained weights.h5, and measures the per-channel
scale of the LearnableIndicators output (the tensor that feeds the Bi-GRU).
Writes results.json next to this script. CPU only.
"""
import json
import os
import sys
import time

import numpy as np

import neural_trade  # noqa: F401  (before tensorflow)
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.data.processor import DataProcessor
from neural_trade.indicators import Indicators, indicator_instances
from neural_trade.models.registry import Models
from neural_trade.utils.seeding import seed_everything, set_arithmetic_rewrite

OUT = os.path.dirname(os.path.abspath(__file__))
CELL = ("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/"
        "20261006T075146Z-61014d0-d9a2d6d3-control__f-96__s0")
CSV = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"

t0 = time.time()
import yaml
raw = yaml.safe_load(open(os.path.join(CELL, "config.yaml"), encoding="utf-8"))
raw["CSV_PATH"] = CSV
try:
    cfg = Config.from_dict(raw)
except Exception as exc:  # fields removed since 61014d0
    print("strict load failed:", exc)
    cfg = Config.from_dict(raw, strict=False)
print("config", cfg.MODEL_NAME, cfg.FOLD_INDEX, cfg.INPUT_SERIES, cfg.ATTENTION_MODE, flush=True)

dp = DataProcessor(cfg)
df, close = dp.load_and_prepare_data()
(Xtr, ytr, lctr, _etr, Xte, yte, lcte, _ete, ytr_raw, yte_raw, tscaler) = dp.prepare_datasets(df, close)
fold = dp.fold
print("train", Xtr.shape, "test", Xte.shape, "target scale", float(tscaler.scale_[0]),
      "vol_scale", dp.normalizer.vol_scale, f"{time.time()-t0:.0f}s", flush=True)
# timestamps of the blocks, to compare with meta.json
plan_lo = dp._lo or 0
anchors = dp._plan.anchors if dp._plan is not None else None
blk_ts = {}
if anchors is not None:
    ts = df["timestamp"].values
    for name in ("train", "test"):
        idx = getattr(fold, name) + plan_lo
        a = anchors[idx] - 1
        blk_ts[name] = [str(ts[a[0]]), str(ts[a[-1]]), int(len(idx))]
print("block timestamps", blk_ts, flush=True)
del df

# channel names in the layer's order
names = []
for fam_name, insts in indicator_instances(cfg).items():
    fam = Indicators.get(fam_name)
    for i in range(len(insts)):
        for ch in fam.channels:
            names.append(f"{fam_name}{i}:{ch.name}")
names.append("raw_close")
print("n channels expected", len(names), flush=True)


def ind_model(seed, weights=None):
    tf.keras.backend.clear_session()
    seed_everything(seed)
    set_arithmetic_rewrite(cfg)
    m = Models.build(cfg.MODEL_NAME, cfg)
    if weights is not None:
        m.load_weights(weights)
    layer = m.get_layer("learnable_indicators")
    # check the Bi-GRU's input is exactly this tensor
    bi = [l for l in m.layers if isinstance(l, tf.keras.layers.Bidirectional)]
    feeds = [l.input.name for l in bi]
    sub = tf.keras.Model(m.input, layer.output)
    return sub, layer.output.name, feeds


def channel_stats(A):
    """A: [N, L, C]. std pooled over windows and positions, per channel."""
    C = A.shape[-1]
    flat = A.reshape(-1, C).astype(np.float64)
    return flat.std(axis=0), np.abs(flat).max(axis=0), flat.mean(axis=0)


def summarise(std, absmax):
    return dict(std_min=float(std.min()), std_median=float(np.median(std)), std_max=float(std.max()),
                n_std_gt10=int((std > 10).sum()), absmax=float(absmax.max()),
                argmin=names[int(std.argmin())], argmax=names[int(std.argmax())],
                argabsmax=names[int(absmax.argmax())])


results = {"blocks": blk_ts, "target_scale": float(tscaler.scale_[0]),
           "vol_scale": float(dp.normalizer.vol_scale), "n_train": int(len(Xtr)),
           "n_test": int(len(Xte)), "names": names}

rng = np.random.default_rng(12345)
sample_idx = np.sort(rng.choice(len(Xtr), 2048, replace=False))

for label, seed, w in (("init_s0", 0, None), ("init_s1", 1, None),
                       ("trained", 0, os.path.join(CELL, "weights.h5"))):
    sub, out_name, feeds = ind_model(seed, w)
    print(label, "indicators output", out_name, "bi-gru inputs", feeds, flush=True)
    Atr = sub.predict(Xtr, batch_size=512, verbose=0)
    Ate = sub.predict(Xte, batch_size=512, verbose=0)
    assert Atr.shape[-1] == len(names), (Atr.shape, len(names))
    s_tr, m_tr, mu_tr = channel_stats(Atr)
    s_te, m_te, mu_te = channel_stats(Ate)
    s_smp, m_smp, _ = channel_stats(Atr[sample_idx])
    ratio = s_te / s_tr
    r = {"bigru_input": feeds, "indicator_output": out_name,
         "train_all": summarise(s_tr, m_tr), "train_2048": summarise(s_smp, m_smp),
         "test_all": summarise(s_te, m_te),
         "ratio_test_train_median": float(np.median(ratio)),
         "ratio_q10_q90": [float(np.quantile(ratio, 0.1)), float(np.quantile(ratio, 0.9))],
         "ratio_min_max": [float(ratio.min()), float(ratio.max())],
         "per_channel": {n: dict(std_tr=float(a), std_te=float(b), absmax_tr=float(c), mean_tr=float(d))
                         for n, a, b, c, d in zip(names, s_tr, s_te, m_tr, mu_tr)}}
    # 20 different random 2,048-window draws: sampling spread of the summary numbers
    draws = []
    for k in range(20):
        idx = np.sort(np.random.default_rng(k).choice(len(Xtr), 2048, replace=False))
        s, m, _ = channel_stats(Atr[idx])
        draws.append([s.min(), np.median(s), s.max(), (s > 10).sum(), m.max()])
    draws = np.array(draws, dtype=float)
    r["draws20_min_med_max"] = {k: [float(draws[:, j].min()), float(np.median(draws[:, j])),
                                    float(draws[:, j].max())]
                                for j, k in enumerate(["std_min", "std_median", "std_max", "n_gt10", "absmax"])}
    # block bootstrap over contiguous train windows (block 80 = lookback + max horizon)
    B, blk = 200, 80
    nb = len(Atr) // blk
    boot = []
    brng = np.random.default_rng(7)
    for _ in range(B):
        pick = brng.integers(0, nb, nb)
        idx = (pick[:, None] * blk + np.arange(blk)[None, :]).ravel()
        s, m, _ = channel_stats(Atr[idx])
        s2, _, _ = channel_stats(Ate[(brng.integers(0, len(Ate) // blk, len(Ate) // blk)[:, None] * blk
                                     + np.arange(blk)[None, :]).ravel()])
        boot.append([np.median(s), s.max(), (s > 10).sum(), np.median(s2 / s)])
    boot = np.array(boot, dtype=float)
    r["block_boot_ci95"] = {k: [float(np.quantile(boot[:, j], 0.025)), float(np.quantile(boot[:, j], 0.975))]
                            for j, k in enumerate(["std_median", "std_max", "n_gt10", "ratio_median"])}
    # per-time-position view (std over windows at each of the 60 positions, then median over positions)
    pos_std = Atr.std(axis=0)  # [L, C]
    r["last_bar_std_summary"] = summarise(Atr[:, -1, :].std(axis=0), np.abs(Atr[:, -1, :]).max(axis=0))
    r["median_over_positions_std_summary"] = summarise(np.median(pos_std, axis=0), m_tr)
    results[label] = r
    print(label, json.dumps({k: r[k] for k in ("train_all", "train_2048", "test_all",
                                                 "ratio_test_train_median", "block_boot_ci95",
                                                 "draws20_min_med_max")}, indent=1), flush=True)
    del Atr, Ate

with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
    json.dump(results, fh, indent=1)
print(f"done {time.time()-t0:.0f}s")
