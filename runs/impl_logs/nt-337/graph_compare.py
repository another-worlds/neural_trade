"""NT-337: the traced train_step and test_step graphs of one model, as a canonical list, to compare two code trees.

usage: graph_compare.py OUT.json {default|close}
Run with PYTHONPATH pointing at the code tree. Builds the model of the engine test's cell (default: the shipped
defaults, OHLCV input, so Grappler's arithmetic rewrite is off; close: the harness tiny profile's close-only input,
rewrite on) through trainer.train_and_evaluate for one epoch, then traces tf.function(model.train_step) and
tf.function(model.test_step) on the first training batch and writes every node of each traced graph in creation order:
name, op and inputs, plus a sha256 of the list. Two trees whose lists are equal trace the same graph op for op.
Also counts AutoGraph warnings logged during the run.
"""
import argparse
import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("which", choices=["default", "close"])
a = ap.parse_args()
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import neural_trade  # noqa: E402
import tensorflow as tf  # noqa: E402
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402
from neural_trade.training.trainer import train_and_evaluate  # noqa: E402

warnings = []


class _Catch(logging.Handler):
    def emit(self, record):
        if "AutoGraph" in record.getMessage():
            warnings.append(record.getMessage()[:200])


tf.get_logger().addHandler(_Catch())
tmp = Path(tempfile.mkdtemp(prefix="nt337gc_", dir=os.environ.get("DIAG_TMP")))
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
over = dict(EPOCHS=1, BATCH_SIZE=32, MAX_SEQUENCE_COUNT=600, CSV_PATH=str(tmp / "bars.csv"),
            SCALER_PATH=str(tmp / "scaler.joblib"), MODEL_PATH=str(tmp / "weights.h5"), CALLBACKS=[])
if a.which == "close":
    over.update(INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, VARIANCE_CONTEXT=False, MA_SPANS=[5],
                MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}], RSI_PERIODS=[14], BB_PERIODS=[20],
                STRICT_LOSS_MASKS=True)
train_and_evaluate(config=Config().override(**over), epochs=1, force=True, calibrate=False, fit_calibration=False,
                   save_artifacts=False)
model, train = CAP["model"], CAP["train"]
batch = next(iter(train))
out = {"which": a.which, "src": os.path.dirname(os.path.dirname(neural_trade.__file__)),
       "rewrite_on": bool(tf.config.optimizer.get_experimental_options().get("arithmetic_optimization", True))}
for name, step in (("train_step", model.train_step), ("test_step", model.test_step)):
    g = tf.function(step).get_concrete_function(batch).graph
    nodes = [[op.name, op.type, [t.name for t in op.inputs]] for op in g.get_operations()]
    out[name] = {"n_ops": len(nodes), "sha256": hashlib.sha256(json.dumps(nodes).encode()).hexdigest(),
                 "op_types": sorted({n[1] for n in nodes}), "nodes": nodes}
out["autograph_warnings"] = warnings
json.dump(out, open(a.out, "w"))
print(a.which, out["src"], "rewrite_on", out["rewrite_on"], {k: (out[k]["n_ops"], out[k]["sha256"][:16])
                                                             for k in ("train_step", "test_step")},
      "autograph warnings:", len(warnings), flush=True)
