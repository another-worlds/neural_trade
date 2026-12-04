"""NT-373: build gru_attention (QA's setup) with one probe variant, run ONE train step, so that Grappler optimizes the
train step's function; run with TF_CPP_VMODULE=meta_optimizer=1 to get its per-optimizer summary on stderr.

    TF_CPP_VMODULE=meta_optimizer=1 python grappler_log.py off|never|never:fwd|never:noop [--rewrite on|off]
"""
import argparse
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
ap = argparse.ArgumentParser()
ap.add_argument("variant")
ap.add_argument("--rewrite", default="on")
a = ap.parse_args()

import neural_trade  # noqa: E402,F401
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.registries.models import Models  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402
from neural_trade.utils.seeding import seed_everything  # noqa: E402

variant, _, patch = a.variant.partition(":")
if patch:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import probe_variants  # noqa: E402
    if patch in probe_variants.TRAIN_STEPS:
        CustomTrainModel.train_step = probe_variants.TRAIN_STEPS[patch]
    else:
        CustomTrainModel._run_gradient_probe = getattr(probe_variants, patch)
kw = {"off": dict(PROBE_GRADIENTS=False), "never": dict(PROBE_GRADIENTS=True, PROBE_EVERY=10 ** 6)}[variant]
seed_everything(0)
tf.keras.backend.clear_session()
tf.config.optimizer.set_experimental_options({"arithmetic_optimization": a.rewrite == "on"})
cfg = Config(MODEL_NAME="gru_attention", **kw)
base = Models.build(cfg.MODEL_NAME, cfg)
m = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg, inputs=base.inputs,
                     outputs=base.outputs)
m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
rng = np.random.default_rng(3)
shape = (32,) + tuple(base.input_shape[1:])
x = tf.constant(rng.normal(0, 1, size=shape).astype(np.float32))
lc = tf.constant((60_000.0 + rng.normal(0, 500, size=(32, 1))).astype(np.float32))
y = tf.constant(rng.normal(0, 40, size=(32, 3)).astype(np.float32))
ext = tf.constant(rng.normal(0, 60, size=(32, 3)).astype(np.float32))
step = tf.function(m.train_step)
print("concrete:", step.get_concrete_function((x, y, lc, ext)).name, file=sys.stderr, flush=True)
step((x, y, lc, ext))
print("done", file=sys.stderr, flush=True)
