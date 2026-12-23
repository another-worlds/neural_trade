"""NT-387 (evidence for the report's findings, not a criterion): which epoch means stay non-finite after a real
non-finite input, with the fix in place.

    PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 python nan_sources_probe.py --src <checkout>/src

The tiny functional model of tests/conftest.py (make_loss_model), the loss weights of tests/test_masked_steps_nt385.py
(_config), three batches of 48, 30 and 40 samples, the middle one bad, eagerly, at TRAIN_METRICS_EVERY 1. Two bad
inputs: a NaN target (one sample of h1) and a NaN input value (one sample's first bar). For each, on the validation
side (test_step) and the training side (train_step), it prints the guards that fired, the epoch means that are not
finite, and the NT-387 keys (crps_*, soft_ece_*) with their values.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.path.abspath(args.src))

import neural_trade  # noqa: E402,F401  (before tensorflow)
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402

assert os.path.abspath(neural_trade.__file__).startswith(os.path.abspath(args.src)), neural_trade.__file__
SIZES = (48, 30, 40)
NT387 = [f"{t}_{s}" for t in ("crps", "soft_ece") for s in ("loss", "h0", "h1", "h2")]


def model():
    cfg = Config(LAMBDA_CRPS=0.3, LAMBDA_SOFT_ECE=0.2, LAMBDA_T_PERP=0.1, LAMBDA_CASIMIR=0.1, LAMBDA_HD=0.1,
                 LAMBDA_IFE=0.1, LAMBDA_VAC_OVERFLOW=0.1, LAMBDA_VAC=0.1, TRAIN_METRICS_EVERY=1)
    inp = tf.keras.Input(shape=(60,), name="close_window")
    outs = [tf.keras.layers.Dense(1, name=f"head_{i}")(inp) for i in range(10)]
    base = tf.keras.Model(inp, outs, name="tiny_base")
    m = CustomTrainModel(base_model=base, pred_scale=261.0, pred_mean=3.2, config=cfg, inputs=base.inputs,
                         outputs=base.outputs)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    return m


def batch(rng, b, bad):
    x = rng.normal(0.0, 1.0, size=(b, 60)).astype(np.float32)
    y = rng.normal(0.0, 1.0, size=(b, 3)).astype(np.float32)
    if bad == "nan_target":
        y[0, 1] = np.nan
    elif bad == "nan_input":
        x[0, 0] = np.nan
    lc = (110_000.0 + rng.normal(0.0, 550.0, size=(b, 1))).astype(np.float32)
    ext = rng.normal(0.0, 200.0, size=(b, 3)).astype(np.float32)
    return tuple(tf.constant(a) for a in (x, y, lc, ext))


for bad in ("nan_target", "nan_input"):
    for side in ("val", "train"):
        tf.keras.backend.clear_session()
        m = model()
        rng = np.random.default_rng(3)
        for s, b in enumerate(SIZES):
            data = batch(rng, b, bad if s == 1 else None)
            if side == "val":
                logs = m.test_step(data)
            else:
                m.train_step(data)
        if side == "train":
            logs = m.train_epoch_logs()
        logs = {k: float(v) for k, v in logs.items()}
        fired = sorted(k[len("masked_"):] for k, v in logs.items() if k.startswith("masked_") and v > 0)
        nonfinite = sorted(k for k, v in logs.items() if not math.isfinite(v))
        print(f"== {bad}, {side}: guards fired {fired}")
        print(f"   non-finite epoch means ({len(nonfinite)}): {nonfinite}")
        print("   NT-387 keys: " + ", ".join(f"{k} {logs[k]:.6g}" for k in NT387))
        if side == "train":
            print(f"   nonfinite_grad_steps {logs.get('nonfinite_grad_steps')}")
