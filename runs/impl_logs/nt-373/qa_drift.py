"""QA NT-354 r1's probe_drift.py (D:/Разобрать/nt/nt_qa/nt354r1/probe_drift.py), unchanged in what it trains and
compares, with two additions for NT-373: --rewrite (Grappler's arithmetic rewrite: tf = TensorFlow's default, left
untouched as QA's script did; on; off; auto = utils.seeding.set_arithmetic_rewrite as the trainer does) and
--variants (a comma list of off / never / everyN, compared against the first).

    PYTHONPATH=<tree>/src python qa_drift.py [--steps 4] [--batch 32] [--rewrite tf] [--variants off,off,every2]
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--model", default="gru_attention")
ap.add_argument("--rewrite", default="tf", choices=["tf", "on", "off", "auto"])
ap.add_argument("--variants", default="off,off,every2")
ap.add_argument("--cfg", default="", help="extra Config overrides k=v;k=v (python literals)")
a = ap.parse_args()

import ast  # noqa: E402

import neural_trade  # noqa: E402,F401
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.registries.models import Models  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402
from neural_trade.utils.seeding import seed_everything, set_arithmetic_rewrite  # noqa: E402


def probe_kw(variant):
    if variant == "off":
        return dict(PROBE_GRADIENTS=False)
    if variant == "never":
        return dict(PROBE_GRADIENTS=True, PROBE_EVERY=10 ** 6)
    return dict(PROBE_GRADIENTS=True, PROBE_EVERY=int(variant[5:]))


_ORIGINAL = {"probe": CustomTrainModel._run_gradient_probe, "train_step": CustomTrainModel.train_step}


def _apply_patch(name):
    """`variant:patch`: the probe body (probe_variants.<patch>) or the train step (probe_variants.TRAIN_STEPS[patch])."""
    CustomTrainModel._run_gradient_probe = _ORIGINAL["probe"]
    CustomTrainModel.train_step = _ORIGINAL["train_step"]
    if not name:
        return
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import probe_variants
    if name in getattr(probe_variants, "TRAIN_STEPS", {}):
        CustomTrainModel.train_step = probe_variants.TRAIN_STEPS[name]
    else:
        CustomTrainModel._run_gradient_probe = getattr(probe_variants, name)


def run(variant):
    variant, _, patch = variant.partition(":")
    _apply_patch(patch)
    seed_everything(0)
    tf.keras.backend.clear_session()
    extra = {k.strip(): ast.literal_eval(v.strip()) for k, _, v in (kv.partition('=') for kv in filter(None, a.cfg.split(';')))}
    cfg = Config(MODEL_NAME=a.model, **probe_kw(variant), **extra)
    if a.rewrite == "auto":
        set_arithmetic_rewrite(cfg)
    elif a.rewrite in ("on", "off"):
        tf.config.optimizer.set_experimental_options({"arithmetic_optimization": a.rewrite == "on"})
    base = Models.build(cfg.MODEL_NAME, cfg)
    m = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg, inputs=base.inputs,
                         outputs=base.outputs)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    n = m.n_horizons
    rng = np.random.default_rng(3)
    step = tf.function(m.train_step)
    shape = (a.batch,) + tuple(base.input_shape[1:])
    hist = [[v.numpy().copy() for v in m.trainable_variables]]
    for _ in range(a.steps):
        x = tf.constant(rng.normal(0, 1, size=shape).astype(np.float32))
        lc = tf.constant((60_000.0 + rng.normal(0, 500, size=(a.batch, 1))).astype(np.float32))
        y = tf.constant(rng.normal(0, 40, size=(a.batch, n)).astype(np.float32))
        ext = tf.constant(rng.normal(0, 60, size=(a.batch, n)).astype(np.float32))
        step((x, y, lc, ext))
        hist.append([v.numpy().copy() for v in m.trainable_variables])
    names = [v.name for v in m.trainable_variables]
    opts = tf.config.optimizer.get_experimental_options()
    return hist, names, opts.get("arithmetic_optimization", "tf default (on)")


variants = a.variants.split(",")
print(f"model {a.model}, steps {a.steps}, batch {a.batch}, rewrite {a.rewrite}, cfg {a.cfg!r}")
runs = [(v, run(v)) for v in variants]
(l0, (off, names, rw0)) = runs[0]
print("arithmetic_optimization per run:", [r[1][2] for r in runs])
for label, (other, _, _) in runs[1:]:
    print(f"{l0} vs {label}")
    for k in range(len(off)):
        diffs = [(np.max(np.abs(x - y)) / (np.max(np.abs(x)) + 1e-30), nm) for x, y, nm in zip(off[k], other[k], names)
                 if not np.array_equal(x, y)]
        worst = max(diffs) if diffs else (0.0, "")
        print(f"  after step {k}: {len(diffs)} of {len(names)} vars differ; max rel {worst[0]:.3g} ({worst[1]})")
