"""NT-373: the new test's comparison (tests/test_probe_neutral_nt373.py) against three ways the probe-on run can differ.

    PYTHONPATH=<tree>/src python mutations.py none|no_restore|nudge|rewrite_on

- none: the code as it is, the test's own setting (the rewrite as the trainer sets it: off). Expect no difference.
- no_restore: the probe does not put back the mask counters its own objective calls tallied. Expect masked_* to differ.
- nudge: after the probe, one weight moves by 1e-6. Expect the weights to differ from the first probed step on.
- rewrite_on: the code as it is, Grappler's arithmetic rewrite forced on (TensorFlow's default, QA's script). Expect the
  weights to differ, and the same for a probe-off rebuild (off2).
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
mode = sys.argv[1]
TREE = os.environ["NT373_TREE"]
sys.path.insert(0, TREE)

import neural_trade  # noqa: E402,F401
import tensorflow as tf  # noqa: E402

import tests.test_probe_neutral_nt373 as t  # noqa: E402
from neural_trade.training import custom_model as cm  # noqa: E402

original = cm.CustomTrainModel._run_gradient_probe
if mode == "no_restore":
    cm._AccumSlot.restore = lambda self, snap: None
elif mode == "nudge":
    def nudged(self, *args):
        original(self, *args)
        v = self.trainable_variables[0]
        v.assign_add(tf.fill(tf.shape(v), tf.constant(1e-6, v.dtype)))
    cm.CustomTrainModel._run_gradient_probe = nudged


class _MP:  # pytest's monkeypatch, enough for _inject_nonfinite_crps
    def setattr(self, obj, name, value):
        setattr(obj, name, value)


t._inject_nonfinite_crps(_MP())
rewrite = mode == "rewrite_on"
labels = [("off", {}), ("every1", {"PROBE_EVERY": 1}), ("every2", {"PROBE_EVERY": 2})]
if rewrite:
    labels.insert(1, ("off2", {}))
runs = {}
for label, probe in labels:
    cfg = t._config(PROBE_GRADIENTS=bool(probe), **probe)
    tf.config.optimizer.set_experimental_options({"arithmetic_optimization": rewrite})
    runs[label] = t._train(cfg)
print(f"mode {mode}: arithmetic rewrite {'on' if rewrite else 'off'}; probe samples after steps 1-4:",
      {k: r["probed"][:-1] for k, r in runs.items()})
for label in [lab for lab, _ in labels[1:]]:
    diff = t.differences(runs["off"], runs[label])
    print(f"off vs {label}: {len(diff)} differences")
    for d in diff[:8]:
        print("   ", d[:220])
