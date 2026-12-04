"""NT-355 investigation: is the 1-ULP val_gauss_dir_f1_h1 flip (strict, close-only, arithmetic rewrite on) caused by
the bookkeeping change, or does it appear between two builds of the same code?"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)
import neural_trade  # noqa: F401,E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

import tests.test_step_bookkeeping as T  # noqa: E402
from tests.step_bookkeeping_base import BaseBookkeepingModel  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402


class MP:  # minimal monkeypatch
    def __init__(self):
        self.saved = []

    def setattr(self, obj, name, value):
        self.saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)


rewrite = sys.argv[1] if len(sys.argv) > 1 else "on"
pairs = sys.argv[2].split(",") if len(sys.argv) > 2 else ["base", "base", "new", "new"]
cfg = T._small_config(STRICT_LOSS_MASKS=True)
tf.config.optimizer.set_experimental_options({"arithmetic_optimization": rewrite == "on"})
T._inject_nonfinite_terms(MP())
train, val = T._synthetic_data(cfg, 4 * T.BATCH, seed=1), T._synthetic_data(cfg, 2 * T.BATCH, seed=2)
runs = []
for who in pairs:
    cls = BaseBookkeepingModel if who == "base" else CustomTrainModel
    runs.append((who, T._train(T._small_config(STRICT_LOSS_MASKS=True), cls, train, val, 250.0, 0.0)))
for who, r in runs:
    h = r[1]
    print(who, "val_gauss_dir_f1_h1", [float(np.float32(v)).hex() for v in h["val_gauss_dir_f1_h1"]],
          "val_loss", h["val_loss"])
ref = runs[0][1]
for who, r in runs[1:]:
    diffs = [k for k in sorted(ref[1]) if not np.array_equal(np.asarray(ref[1][k]), np.asarray(r[1][k]), equal_nan=True)]
    wdiff = sum(1 for a, b in zip(ref[2], r[2]) if a.tobytes() != b.tobytes())
    print(f"{runs[0][0]} vs {who}: history keys differing {diffs}; weights differing {wdiff}")
