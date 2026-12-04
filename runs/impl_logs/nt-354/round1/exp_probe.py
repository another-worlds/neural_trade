"""NT-354 repair round 1, CPU experiment: the probe's Jacobian variants under TF_DETERMINISTIC_OPS=1.

Each run builds one model, compiles it, wraps train_step in a tf.function and trains a few steps on fixed random batches,
with the probe's Jacobian replaced in-process (GradientTape.jacobian is patched; nothing in src changes):
  current   TF's own non-pfor Jacobian (gather row i of the targets, its gradient densified by UnsortedSegmentSum)
  vjp       one vector-Jacobian product per row, tape.gradient(targets, vars, output_gradients=one_hot(i)), in TF's
            for_loop, unconnected gradients as zeros (no gather)
  vjp_none  the same with unconnected gradients left as None (TF's for_loop then passes their TensorArrays through)
  cpu       TF's own Jacobian under tf.device("/CPU:0")
Writes JSON: per-step wall times, the probe's logs after the run, the weights' checksum, and the traced graph's
non-deterministic-on-GPU ops. Grappler's warnings go to stderr (TF_CPP_MIN_LOG_LEVEL=0): run with 2> a log file.

    python exp_probe.py OUT.json --model tiny|gru_attention|... --variant current|vjp|vjp_none|cpu|off
        [--every N] [--steps K] [--batch B]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"

import neural_trade  # noqa: F401,E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow.python.eager import backprop  # noqa: E402
from tensorflow.python.ops.parallel_for.control_flow_ops import for_loop  # noqa: E402

MODEL_FIT = {"linear_indicators": {"TRUNK_INPUT_NORM": "none", "VARIANCE_CONTEXT": False},
             "gru_small": {"VARIANCE_CONTEXT": False}}
_ORIG = backprop.GradientTape.jacobian


def _vjp_jacobian(zeros):
    def jacobian(self, target, sources, unconnected_gradients=tf.UnconnectedGradients.NONE, parallel_iterations=None,
                 experimental_use_pfor=True):
        n_t = int(target.shape[0])
        mode = tf.UnconnectedGradients.ZERO if zeros else unconnected_gradients

        def row(i):
            return self.gradient(target, sources, output_gradients=tf.one_hot(i, n_t, dtype=target.dtype),
                                 unconnected_gradients=mode)

        return for_loop(row, [target.dtype] * len(sources), n_t, parallel_iterations=parallel_iterations)
    return jacobian


def _cpu_jacobian(self, *args, **kwargs):
    with tf.device("/CPU:0"):
        return _ORIG(self, *args, **kwargs)


def build(model_name, probe, every):
    from neural_trade.core.config import Config
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.utils.seeding import seed_everything

    seed_everything(0)
    tf.keras.backend.clear_session()
    kw = dict(PROBE_GRADIENTS=probe, PROBE_EVERY=every, **MODEL_FIT.get(model_name, {}))
    if model_name == "tiny":
        cfg = Config(**kw)
        inp = tf.keras.Input(shape=(60,), name="close_window")
        outs = [tf.keras.layers.Dense(1, name=f"head_{i}")(inp) for i in range(10)]
        base = tf.keras.Model(inp, outs, name="tiny_base")
    else:
        cfg = Config(MODEL_NAME=model_name, **kw)
        base = Models.build(cfg.MODEL_NAME, cfg)
    m = CustomTrainModel(base_model=base, pred_scale=250.0, pred_mean=0.0, config=cfg, inputs=base.inputs,
                         outputs=base.outputs)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3))
    return m


RAISE = {"UnsortedSegmentSum", "UnsortedSegmentProd", "SegmentSum", "SegmentProd", "SegmentMean"}


def graph_scan(cf):
    gd = cf.graph.as_graph_def()
    nodes = [("", n) for n in gd.node] + [(f.signature.name, n) for f in gd.library.function for n in f.node_def]
    return sorted({f"{fn or '<top>'}:{n.name}:{n.op}:{n.device}" for fn, n in nodes if n.op in RAISE})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", default="tiny")
    ap.add_argument("--variant", default="current", choices=["current", "vjp", "vjp_none", "cpu", "off"])
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--steps", type=int, default=7)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(argv)
    if a.variant == "vjp":
        backprop.GradientTape.jacobian = _vjp_jacobian(True)
    elif a.variant == "vjp_none":
        backprop.GradientTape.jacobian = _vjp_jacobian(False)
    elif a.variant == "cpu":
        backprop.GradientTape.jacobian = _cpu_jacobian
    m = build(a.model, a.variant != "off", a.every)
    rng = np.random.default_rng(3)
    shape = tuple(m.base_model.input_shape[1:])
    n = m.n_horizons
    batches = []
    for _ in range(a.steps):
        batches.append((tf.constant(rng.normal(0, 1, size=(a.batch,) + shape).astype(np.float32)),
                        tf.constant(rng.normal(0, 1, size=(a.batch, n)).astype(np.float32)),
                        tf.constant((110_000.0 + rng.normal(0, 500, size=(a.batch, 1))).astype(np.float32)),
                        tf.constant(rng.normal(0, 200, size=(a.batch, n)).astype(np.float32))))
    step = tf.function(m.train_step)
    t0 = time.perf_counter()
    cf = step.get_concrete_function(batches[0])
    trace_s = time.perf_counter() - t0
    times = []
    for k, b in enumerate(batches):
        t = time.perf_counter()
        out = step(b)
        float(out["loss"])
        times.append(time.perf_counter() - t)
        print(f"step {k + 1}: {times[-1]:.3f} s (probed: {(k + 1) % a.every == 0 and a.variant != 'off'})",
              file=sys.stderr, flush=True)
    logs = m.train_epoch_logs()
    probe = {k: float(v) for k, v in logs.items() if k.startswith("probe_")}
    w = hashlib.sha256(b"".join(v.numpy().tobytes() for v in m.trainable_variables)).hexdigest()
    res = {"model": a.model, "variant": a.variant, "every": a.every, "steps": a.steps, "batch": a.batch,
           "trace_s": round(trace_s, 2), "step_s": [round(t, 4) for t in times],
           "probed_steps": [k + 1 for k in range(a.steps) if (k + 1) % a.every == 0 and a.variant != "off"],
           "weights_sha256": w, "probe": probe, "raise_ops": graph_scan(cf)}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("model", "variant", "trace_s", "step_s", "weights_sha256", "raise_ops")}))


if __name__ == "__main__":
    sys.exit(main())
