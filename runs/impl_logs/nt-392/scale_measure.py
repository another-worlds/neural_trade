"""NT-136 criterion 2: each indicator channel's RMS, and the Bi-GRU's gate pre-activations at initialisation, with
Config.INDICATOR_NORMALIZE off and on (and at the composition corners of NT-392 / NT-369 / NT-394).

256 seeded training windows (rng 136) of the default fold on the bundled file, normalised as the model sees them
(window_relative, the variance-context channels set aside as the model does). For each configuration: every channel's
RMS over windows and bars (the criterion: at most 5), and the share of the update (z) and reset (r) gates'
pre-activations beyond |4| in a freshly initialised Bi-GRU(64) (Keras defaults, three weight draws), with the layer's
output fed as TRUNK_INPUT_NORM 'none' leaves it and as 'standardize' would (per-channel mean and std over these
windows, the std floored as models/layers/trunk_input_norm.py floors it). The criterion: under 5% beyond |4|.

Usage: python scale_measure.py <out.json>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import neural_trade  # noqa: F401  (CUDA DLLs, TF_DETERMINISTIC_OPS)
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.data.processor import split_arrays
from neural_trade.data.scaling import WindowNormalizer, fit_target_scaler
from neural_trade.indicators import Indicators, channel_affine, indicator_instances, num_learnable_logits
from neural_trade.models.layers import LearnableIndicators
from neural_trade.models.layers.trunk_input_norm import STD_FLOOR

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tests.test_indicator_scale import gru_preactivations  # noqa: E402  (the test's own recurrence)

CONFIGS = {
    "off": {},
    "normalize": {"INDICATOR_NORMALIZE": True},
    "warmup_fill": {"INDICATOR_WARMUP": "fill"},
    "warmup_fill+normalize": {"INDICATOR_WARMUP": "fill", "INDICATOR_NORMALIZE": True},
    "warmup_fill+ratio_floor": {"INDICATOR_WARMUP": "fill", "INDICATOR_RATIO_FLOOR": 1e-4},
    "all_on": {"INDICATOR_WARMUP": "fill", "INDICATOR_RATIO_FLOOR": 1e-4, "INDICATOR_VOLUME_FLOOR": 1e-3,
               "INDICATOR_NORMALIZE": True},
}


def windows(n=256, seed=136):
    cfg = Config()
    blocks = split_arrays(cfg)
    series = list(cfg.INPUT_SERIES)
    xm = blocks["train"]["X_model"][..., :len(series)]
    norm = WindowNormalizer.fit("window_relative", xm, fit_target_scaler(blocks["train"]["y"]), input_series=series)
    idx = np.sort(np.random.default_rng(seed).choice(len(xm), size=n, replace=False))
    return norm.transform(xm[idx], blocks["train"]["last_close"][idx]), int(len(xm))


def names(cfg):
    out = []
    for name, insts in indicator_instances(cfg).items():
        fam = Indicators.get(name)
        out += [f"{name}[{i}].{ch.name}" for i in range(len(insts)) for ch in fam.channels]
    return out + ["close_raw"]


def main(out_path):
    t0 = time.time()
    x, n_train = windows()
    rows = {}
    for key, kw in CONFIGS.items():
        cfg = Config(**kw)
        layer = LearnableIndicators(cfg)
        out = layer([tf.constant(x), tf.zeros([x.shape[0], num_learnable_logits(cfg)])]).numpy().astype(np.float64)
        rms = np.sqrt(np.mean(np.square(out), axis=(0, 1)))
        nm = names(cfg)
        order = np.argsort(rms)[::-1]
        mean, std = out.mean(axis=(0, 1)), np.maximum(out.std(axis=(0, 1)), STD_FLOOR)
        gates = {}
        for trunk, feed in (("none", out), ("standardize", (out - mean) / std)):
            z_share, r_share = [], []
            for seed in range(3):
                z, r = gru_preactivations(feed, seed=seed)
                z_share.append(float(np.mean(np.abs(z) > 4.0)))
                r_share.append(float(np.mean(np.abs(r) > 4.0)))
            gates[trunk] = {"z_beyond_4": z_share, "r_beyond_4": r_share,
                            "z_max_abs": float(np.abs(z).max()), "r_max_abs": float(np.abs(r).max())}
        rows[key] = {"config": kw, "finite": bool(np.isfinite(out).all()), "n_channels": int(out.shape[-1]),
                     "rms_max": float(rms.max()), "rms_median": float(np.median(rms)),
                     "channels_rms_above_5": int((rms > 5.0).sum()),
                     "top5_rms": [[nm[k], round(float(rms[k]), 3)] for k in order[:5]],
                     "rms": {nm[k]: round(float(rms[k]), 4) for k in range(len(nm))},
                     "affine": {nm[k]: list(a) for k, a in enumerate(
                         [channel_affine(ch) for name, insts in indicator_instances(cfg).items()
                          for _ in insts for ch in Indicators.get(name).channels] + [(0.0, 1.0)])},
                     "gru": gates}
        print(f"{key:26s} rms max {rms.max():9.3f} median {np.median(rms):7.3f} >5: {(rms > 5).sum():2d} | "
              f"none z {np.mean(gates['none']['z_beyond_4']):.3f} r {np.mean(gates['none']['r_beyond_4']):.3f} | "
              f"std z {np.mean(gates['standardize']['z_beyond_4']):.3f} r "
              f"{np.mean(gates['standardize']['r_beyond_4']):.3f} | top {[n for n, _ in rows[key]['top5_rms'][:3]]}",
              flush=True)
    out = {"n_windows": int(x.shape[0]), "train_windows": n_train, "seed": 136, "gru_units": 64, "gru_seeds": [0, 1, 2],
           "std_floor": STD_FLOOR, "rows": rows, "seconds": round(time.time() - t0, 1)}
    Path(out_path).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"done in {out['seconds']} s -> {out_path}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
