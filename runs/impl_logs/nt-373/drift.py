"""NT-373 reproduction: train gru_attention K graph-mode steps in ONE process under several probe settings, same seed
and batches; after each step compare every trainable variable (and the optimizer slots) against the first variant.

    PYTHONPATH=<tree>/src python drift.py --variants off,off,never,every2 [--steps 5] [--batch 32] [--rewrite auto]

Variants: off (PROBE_GRADIENTS False), never (on, PROBE_EVERY 10**6: compiled in, never fires), everyN (on, PROBE_EVERY N).
--rewrite: auto (utils.seeding.set_arithmetic_rewrite, as the trainer does), on, off.
--patch NAME: replace CustomTrainModel._run_gradient_probe by a variant from probe_variants.py (bisection).
"""
from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=5)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--variants", default="off,off,never,every2")
ap.add_argument("--model", default="gru_attention")
ap.add_argument("--rewrite", default="auto", choices=["auto", "on", "off"])
ap.add_argument("--patch", default="")
ap.add_argument("--cfg", default="", help="extra Config overrides as k=v;k=v (python literals)")
ap.add_argument("--fit", action="store_true", help="train through model.fit (one epoch of --steps batches)")
a = ap.parse_args()

import ast  # noqa: E402

import neural_trade  # noqa: E402,F401
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.registries.models import Models  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402
from neural_trade.training.optim import build_optimizers  # noqa: E402
from neural_trade.utils.seeding import seed_everything, set_arithmetic_rewrite  # noqa: E402

extra = {}
for kv in filter(None, a.cfg.split(";")):
    k, v = kv.split("=", 1)
    extra[k.strip()] = ast.literal_eval(v.strip())

if a.patch:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import probe_variants  # noqa: E402
    CustomTrainModel._run_gradient_probe = getattr(probe_variants, a.patch)
    print("patched _run_gradient_probe ->", a.patch)


def cfg_of(variant):
    if variant == "off":
        kw = dict(PROBE_GRADIENTS=False)
    elif variant == "never":
        kw = dict(PROBE_GRADIENTS=True, PROBE_EVERY=10 ** 6)
    elif variant.startswith("every"):
        kw = dict(PROBE_GRADIENTS=True, PROBE_EVERY=int(variant[5:]))
    else:
        raise ValueError(variant)
    return Config(MODEL_NAME=a.model, **kw, **extra)


def run(variant):
    cfg = cfg_of(variant)
    tf.keras.backend.clear_session()
    if a.rewrite == "auto":
        rw = set_arithmetic_rewrite(cfg)
    else:
        rw = a.rewrite == "on"
        tf.config.optimizer.set_experimental_options({"arithmetic_optimization": rw})
    seed_everything(0)
    base = Models.build(cfg.MODEL_NAME, cfg)
    pair = build_optimizers(cfg)
    m = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg, indicator_optimizer=pair.indicator,
                         inputs=base.inputs, outputs=base.outputs)
    m.compile(optimizer=pair.main)
    n = m.n_horizons
    rng = np.random.default_rng(3)
    shape = (a.batch,) + tuple(base.input_shape[1:])
    batches = []
    for _ in range(a.steps):
        x = rng.normal(0, 1, size=shape).astype(np.float32)
        lc = (60_000.0 + rng.normal(0, 500, size=(a.batch, 1))).astype(np.float32)
        y = rng.normal(0, 1, size=(a.batch, n)).astype(np.float32)
        ext = rng.normal(0, 60, size=(a.batch, len(cfg.EXTENDED_TREND_PERIODS))).astype(np.float32)
        batches.append((x, y, lc, ext))
    hist = [[v.numpy().copy() for v in m.trainable_variables]]
    opt_hist = []
    if a.fit:
        class Rec(tf.keras.callbacks.Callback):
            def on_train_batch_end(self, batch, logs=None):
                hist.append([v.numpy().copy() for v in m.trainable_variables])
                opt_hist.append([v.numpy().copy() for v in pair.main.variables()])
        ds = tf.data.Dataset.from_tensor_slices(tuple(np.concatenate([b[i] for b in batches]) for i in range(4)))
        m.fit(ds.batch(a.batch), epochs=1, verbose=0, shuffle=False, callbacks=[Rec()])
    else:
        step = tf.function(m.train_step)
        for b in batches:
            step(tuple(tf.constant(t) for t in b))
            hist.append([v.numpy().copy() for v in m.trainable_variables])
            opt_hist.append([v.numpy().copy() for v in pair.main.variables()])
    names = [v.name for v in m.trainable_variables]
    opt_names = [v.name for v in pair.main.variables()]
    return hist, names, opt_hist, opt_names, rw


variants = a.variants.split(",")
print(f"model {a.model}, steps {a.steps}, batch {a.batch}, rewrite {a.rewrite}, fit {a.fit}, cfg {extra}")
results = [(v, run(v)) for v in variants]
(ref_label, (ref, names, ref_opt, opt_names, rw0)) = results[0]
print(f"arithmetic rewrite in the runs: {[r[1][4] for r in results]}")
for label, (other, _, other_opt, _, _) in results[1:]:
    print(f"{ref_label} vs {label}")
    for k in range(len(ref)):
        diffs = []
        for x, y, nm in zip(ref[k], other[k], names):
            if x.tobytes() != y.tobytes():
                diffs.append((float(np.max(np.abs(x - y)) / (np.max(np.abs(x)) + 1e-30)), nm))
        worst = max(diffs) if diffs else (0.0, "")
        first = sorted(nm for _, nm in diffs)[:6]
        print(f"  after step {k}: {len(diffs)} of {len(names)} vars differ; max rel {worst[0]:.3g} ({worst[1]}); {first}")
    for k in range(len(ref_opt)):
        nd = [nm for x, y, nm in zip(ref_opt[k], other_opt[k], opt_names) if np.asarray(x).tobytes() != np.asarray(y).tobytes()]
        if nd:
            print(f"  optimizer after step {k + 1}: {len(nd)} of {len(opt_names)} differ, e.g. {nd[:4]}")
