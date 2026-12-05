"""NT-337 criterion 5 (D-018): CPU time of the compiled training step alone, for an interleaved before/after.

usage: step_bench.py OUT.json {close|default} [--epochs 10] [--seqs 2500] [--rewrite-off]
Run with PYTHONPATH pointing at the code tree to time. Trains one epoch through trainer.train_and_evaluate (which
builds the model, sets Grappler's arithmetic rewrite for the config and traces the train function), keeps the model
and its training dataset, then calls model.fit(train, epochs=1) --epochs more times without validation data and
times each call: the same compiled train function, no validation pass, no retrace. The value of a run is the median of
those epochs' seconds per training step.
- close: the harness tiny profile's close-only input (rewrite on), strict mode, DETERMINISTIC_GRU on;
- default: the shipped defaults (OHLCV input, rewrite off).
"""
import argparse
import json
import os
import statistics
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("which", choices=["close", "default"])
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--seqs", type=int, default=2500)
ap.add_argument("--rewrite-off", action="store_true")
ap.add_argument("--eval", type=int, default=0,
                help="instead of training epochs, time this many evaluate() calls on the validation data (the test step)")
a = ap.parse_args()
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import neural_trade  # noqa: E402
import tensorflow as tf  # noqa: E402
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.training import trainer as _trainer  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402

if a.rewrite_off:
    def _off(config):
        tf.config.optimizer.set_experimental_options({"arithmetic_optimization": False})
        return False

    _trainer.set_arithmetic_rewrite = _off
tmp = Path(tempfile.mkdtemp(prefix="nt337sb_", dir=os.environ.get("DIAG_TMP")))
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
    CAP.setdefault("model", self)
    CAP.setdefault("train", args[0])
    CAP.setdefault("val", kw.get("validation_data"))
    return _fit(self, *args, **kw)


CustomTrainModel.fit = _capturing_fit
over = dict(EPOCHS=1, BATCH_SIZE=32, MAX_SEQUENCE_COUNT=a.seqs, CSV_PATH=str(tmp / "bars.csv"),
            SCALER_PATH=str(tmp / "scaler.joblib"), MODEL_PATH=str(tmp / "weights.h5"), CALLBACKS=[])
if a.which == "close":
    over.update(INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, VARIANCE_CONTEXT=False, MA_SPANS=[5],
                MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}], RSI_PERIODS=[14], BB_PERIODS=[20],
                STRICT_LOSS_MASKS=True, DETERMINISTIC_GRU=True, TRAIN_METRICS_EVERY=1)
_trainer.train_and_evaluate(config=Config().override(**over), epochs=1, force=True, calibrate=False,
                            fit_calibration=False, save_artifacts=False)
model, train = CAP["model"], CAP["train"]
per_step = []
if a.eval:
    data = CAP["val"]
    steps = sum(1 for _ in data)
    for _ in range(a.eval):
        t0 = time.perf_counter()
        model.evaluate(data, verbose=0)
        per_step.append((time.perf_counter() - t0) / steps)
else:
    steps = sum(1 for _ in train)
    for _ in range(a.epochs):
        t0 = time.perf_counter()
        _fit(model, train, epochs=1, verbose=0)
        per_step.append((time.perf_counter() - t0) / steps)
out = {"which": a.which, "rewrite_off_forced": a.rewrite_off, "mode": "evaluate" if a.eval else "train",
       "rewrite_on": bool(tf.config.optimizer.get_experimental_options().get("arithmetic_optimization", True)),
       "src": os.path.dirname(os.path.dirname(neural_trade.__file__)), "steps_per_epoch": steps,
       "sec_per_step": per_step, "median": statistics.median(per_step)}
json.dump(out, open(a.out, "w"), indent=1)
print(a.which, out["src"], "rewrite_on", out["rewrite_on"], "median s/step", round(out["median"], 5),
      [round(x, 4) for x in per_step], flush=True)
