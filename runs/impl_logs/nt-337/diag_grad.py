"""NT-337 criterion 4: is the default network's gradient on one batch the same bits every time, in one process?

usage: diag_grad.py OUT.json [--reps 300] [--close]

Trains the engine test's cell for one epoch (the default network: OHLCV input, Grappler's arithmetic rewrite off;
or with --close the close-only harness-like input, rewrite on) through trainer.train_and_evaluate, keeps the model,
then computes the gradient of the objective's total on the first training batch REPS times with the same weights in
one tf.function (training=False, so no dropout draw; the backward pass and its AddN aggregations are as in training).
Each gradient list is hashed; more than one hash means a sum in the backward pass follows thread scheduling. For
the variables whose gradient varies, the max abs difference to the most common value is reported.
"""
import argparse
import collections
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--reps", type=int, default=300)
ap.add_argument("--close", action="store_true")
a = ap.parse_args()
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import neural_trade  # noqa: F401,E402
import tensorflow as tf  # noqa: E402
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402
from neural_trade.training.trainer import train_and_evaluate  # noqa: E402

t0 = time.time()
tmp = Path(tempfile.mkdtemp(prefix="nt337g_", dir=os.environ.get("DIAG_TMP")))
rng = np.random.default_rng(0)
close = (110_000.0 * np.exp(np.cumsum(rng.normal(0.0, 8e-4, size=3_000)))).astype(np.float32)
rng = np.random.default_rng(1)
c = close.astype(np.float64)
o = np.concatenate([[c[0]], c[:-1]])
sp = np.abs(rng.normal(0.0, 15.0, size=c.shape[0]))
pd.DataFrame({"datetime": pd.date_range("2025-10-11 02:30:00", periods=c.shape[0], freq="1min", tz="UTC"),
              "open": o, "high": np.maximum(o, c) + sp, "low": np.minimum(o, c) - sp, "close": c,
              "volume": rng.gamma(shape=2.0, scale=20.0, size=c.shape[0])}).to_csv(tmp / "bars.csv", index=False)
CAP = {}
_fit = CustomTrainModel.fit


def _capturing_fit(self, *args, **kw):
    CAP["model"], CAP["train"] = self, args[0]
    return _fit(self, *args, **kw)


CustomTrainModel.fit = _capturing_fit
over = dict(EPOCHS=1, BATCH_SIZE=32, MAX_SEQUENCE_COUNT=1500, CSV_PATH=str(tmp / "bars.csv"),
            SCALER_PATH=str(tmp / "scaler.joblib"), MODEL_PATH=str(tmp / "weights.h5"), CALLBACKS=[])
if a.close:
    over.update(INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, VARIANCE_CONTEXT=False, MA_SPANS=[5],
                MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}], RSI_PERIODS=[14], BB_PERIODS=[20])
cfg = Config().override(**over)
train_and_evaluate(config=cfg, epochs=1, force=True, calibrate=False, fit_calibration=False, save_artifacts=False)
model, train = CAP["model"], CAP["train"]
x_window, y_true, last_close, extended_trends = next(iter(train))
variables = model.trainable_variables


@tf.function
def grads():
    with tf.GradientTape() as tape:
        y_pred = model(x_window, training=False)[:3 * model.n_horizons]
        c_ = model.custom_loss(x_window, y_true, y_pred, last_close, extended_trends, vacuum_overflow=None)
    return c_.total, tape.gradient(c_.total, variables)


hashes, totals, keep = [], [], {}
for i in range(a.reps):
    total, g = grads()
    arrs = [np.asarray(x) if x is not None else np.zeros(0, np.float32) for x in g]
    h = hashlib.sha256(b"".join(x.tobytes() for x in arrs)).hexdigest()[:16]
    hashes.append(h)
    totals.append(float(total))
    keep.setdefault(h, arrs)
count = collections.Counter(hashes)
common = keep[count.most_common(1)[0][0]]
varying = {}
for h, arrs in keep.items():
    for v, x, y in zip(variables, arrs, common):
        if x.shape == y.shape and not np.array_equal(x, y):
            varying.setdefault(v.name, []).append(float(np.max(np.abs(x.astype(np.float64) - y))))
out = {"close_only": a.close, "rewrite_on": bool(tf.config.optimizer.get_experimental_options()
                                                  .get("arithmetic_optimization", True)),
       "reps": a.reps, "distinct_gradients": dict(count), "distinct_totals": dict(collections.Counter(totals)),
       "varying_variables": varying, "n_variables": len(variables), "wall_s": round(time.time() - t0, 1)}
json.dump(out, open(a.out, "w"), indent=1)
print(f"rewrite_on={out['rewrite_on']} reps={a.reps} distinct gradient lists={len(count)} {dict(count)} "
      f"distinct totals={len(out['distinct_totals'])} varying variables={len(varying)}", flush=True)
