"""NT-354 repair round 1: the noise floor of the probe's Jacobian on one model, in one process. Computes A (TF's gather
Jacobian), B (VJP rows, one forward) and C (VJP rows, a forward per row; the new probe) twice each on the same weights
and batch, and compares every pair by the row-wise relative error ||X_i - Y_i|| / ||Y_i|| (max over rows) and the max
absolute difference against the largest |entry|.

    python jac_noise.py --model gru_attention [--batch 64]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import neural_trade  # noqa: F401,E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow.python.ops.parallel_for.control_flow_ops import for_loop  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_probe import build  # noqa: E402
from jac_equal import forward_terms  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gru_attention")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--parallel", type=int, default=0, help="parallel_iterations for B and C (0 = TF's default)")
    a = ap.parse_args(argv)
    m = build(a.model, True, 50)
    rng = np.random.default_rng(5)
    n = m.n_horizons
    x = tf.constant(rng.normal(0, 1, size=(a.batch,) + tuple(m.base_model.input_shape[1:])).astype(np.float32))
    y = tf.constant(rng.normal(0, 1, size=(a.batch, n)).astype(np.float32))
    lc = tf.constant((110_000.0 + rng.normal(0, 500, size=(a.batch, 1))).astype(np.float32))
    ext = tf.constant(rng.normal(0, 200, size=(a.batch, n)).astype(np.float32))
    all_vars = list(m.trainable_variables)
    n_t = 1 + len(m._probe_terms)
    par = a.parallel or None

    @tf.function
    def jac_a():
        with tf.GradientTape(persistent=True) as tape:
            s = forward_terms(m, x, y, lc, ext)
        j = tape.jacobian(s, all_vars, experimental_use_pfor=False)
        return [tf.reshape(t if t is not None else tf.zeros([n_t] + v.shape.as_list()), [n_t, -1])
                for t, v in zip(j, all_vars)]

    @tf.function
    def jac_b():
        with tf.GradientTape(persistent=True) as tape:
            s = forward_terms(m, x, y, lc, ext)
        j = for_loop(lambda i: tape.gradient(s, all_vars, output_gradients=tf.one_hot(i, n_t, dtype=s.dtype),
                                             unconnected_gradients=tf.UnconnectedGradients.ZERO),
                     [tf.float32] * len(all_vars), n_t, parallel_iterations=par)
        return [tf.reshape(t, [n_t, -1]) for t in j]

    @tf.function
    def jac_c():
        def row(i):
            with tf.GradientTape() as tape:
                s = forward_terms(m, x, y, lc, ext)
            return tape.gradient(s, all_vars, output_gradients=tf.one_hot(i, n_t, dtype=s.dtype),
                                 unconnected_gradients=tf.UnconnectedGradients.ZERO)
        j = for_loop(row, [tf.float32] * len(all_vars), n_t, parallel_iterations=par)
        return [tf.reshape(t, [n_t, -1]) for t in j]

    res = {}
    for name, fn in (("A", jac_a), ("B", jac_b), ("C", jac_c)):
        for k in (1, 2):
            res[f"{name}{k}"] = np.concatenate([t.numpy() for t in fn()], axis=1).astype(np.float64)
    out = {"model": a.model, "batch": a.batch, "parallel_iterations": par or "default (10)",
           "row_norms_A1": [float(v) for v in np.linalg.norm(res["A1"], axis=1)]}
    for p, q in itertools.combinations(sorted(res), 2):
        X, Y = res[p], res[q]
        rel = np.linalg.norm(X - Y, axis=1) / (np.linalg.norm(Y, axis=1) + 1e-30)
        out[f"{p}_vs_{q}"] = {"bitwise": bool(np.array_equal(X, Y)), "max_row_rel": float(rel.max()),
                              "max_abs_over_max_entry": float(np.abs(X - Y).max() / np.abs(Y).max())}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
