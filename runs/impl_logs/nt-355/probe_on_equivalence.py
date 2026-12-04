"""NT-355: with the gradient probe on, the vector bookkeeping still logs what the base's scalars logged, bit for bit.

    python probe_on_equivalence.py

The probe (NT-037, NT-340, NT-354; owned by NT-373) snapshots and restores the mask counters around its own objective
calls; since NT-355 those counters are slots of one vector, so a probe-on run is compared here too. The small network
of tests/test_step_bookkeeping.py, PROBE_GRADIENTS on, PROBE_EVERY 2, the same injected non-finite terms (non-strict)
and clip schedule, Grappler's arithmetic rewrite off; base bookkeeping (tests/step_bookkeeping_base.py) against the
head's. Too slow for the suite on the CPU (the probe's row loop builds a forward and a backward pass per term).
"""
import os
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)
import neural_trade  # noqa: F401,E402
import tensorflow as tf  # noqa: E402

import tests.test_step_bookkeeping as T  # noqa: E402
from tests.step_bookkeeping_base import BaseBookkeepingModel  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402


class MP:  # the monkeypatch the helper expects; this process ends after the comparison
    def setattr(self, obj, name, value):
        setattr(obj, name, value)


print("git HEAD:", subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
print("neural_trade from:", neural_trade.__file__)
tf.config.optimizer.set_experimental_options({"arithmetic_optimization": False})
T._inject_nonfinite_terms(MP())


def cfg():
    return T._small_config(PROBE_GRADIENTS=True, PROBE_EVERY=2)


train, val = T._synthetic_data(cfg(), T.N_TRAIN, seed=1), T._synthetic_data(cfg(), T.N_VAL, seed=2)
base = T._train(cfg(), BaseBookkeepingModel, train, val, 250.0, 0.0)
new = T._train(cfg(), CustomTrainModel, train, val, 250.0, 0.0)
T._assert_identical(base, new)
hist = new[1]
probe_keys = sorted(k for k in hist if k.startswith("probe_"))
masked = {k: v for k, v in hist.items() if k.startswith(("masked_", "val_masked_")) and any(x for x in v)}
print(f"history keys compared: {len(hist)} (probe_* keys: {len(probe_keys)}); weights: {len(new[2])}; "
      f"optimizer variables: {len(new[3])}")
print("probe_grad_share_point_trunk per epoch:", hist.get("probe_grad_share_point_trunk"))
print("mask counters that fired (head run):", masked)
print("grad_clip_steps_main:", hist["grad_clip_steps_main"], "nonfinite_grad_steps:", hist["nonfinite_grad_steps"])
print("probe-on equivalence: every history key, weight and optimizer variable identical bit for bit")
