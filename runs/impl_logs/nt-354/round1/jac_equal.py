"""NT-354 repair round 1: three ways to compute the probe's Jacobian, on the same weights and batch, in one process.

  A  tape.jacobian(stacked, vars, experimental_use_pfor=False): TF's loop, row i = gradient of gather(stacked, i)
  B  TF's for_loop over rows, row i = tape.gradient(stacked, vars, output_gradients=one_hot(i)) on the same tape
  C  TF's for_loop over rows, each iteration recomputes the forward pass and the loss on its own tape, then the same
     vector-Jacobian product (no forward intermediate is captured into the loop)

Prints whether B and C equal A bit for bit, and for each traced variant: the ops that have no deterministic GPU kernel
(UnsortedSegmentSum) and the While inputs produced by a call to a function that Grappler's implementation selector may
swap (a callee with api_implements, the Keras GRU's backend selection).

    python jac_equal.py --model tiny|gru_attention|gru_small|linear_indicators [--batch 64]
"""
from __future__ import annotations

import argparse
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


def forward_terms(m, x, y, lc, ext):
    from neural_trade.core.horizons import predictive_outputs_type
    pred = m(x, training=False)
    heads = predictive_outputs_type(m.n_horizons)(*pred)
    c = m.custom_loss(x, y, pred[:3 * m.n_horizons], lc, ext, vacuum_overflow=heads.vacuum_overflow)
    terms = m._probe_term_values(c)
    return tf.stack([tf.cast(c.total, tf.float32)] + [tf.cast(v, tf.float32) for v in terms.values()])


def scan(cf):
    gd = cf.graph.as_graph_def()
    lib = {f.signature.name: f for f in gd.library.function}
    swappable = {n for n, f in lib.items() if "api_implements" in f.attr}
    nodes = [("", n) for n in gd.node] + [(fn, n) for fn, f in lib.items() for n in f.node_def]
    usum = sorted(f"{fn or '<top>'}:{n.name}" for fn, n in nodes if n.op in ("UnsortedSegmentSum", "UnsortedSegmentProd"))
    producers = {(fn, n.name): n for fn, n in nodes}
    crossing = 0
    for fn, n in nodes:
        if n.op not in ("While", "StatelessWhile"):
            continue
        for inp in n.input:
            p = producers.get((fn, inp.lstrip("^").split(":")[0]))
            if p is not None and p.op in ("PartitionedCall", "StatefulPartitionedCall") and p.attr["f"].func.name in swappable:
                crossing += 1
    return usum, crossing


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tiny")
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(argv)
    m = build(a.model, True, 50)
    rng = np.random.default_rng(5)
    n = m.n_horizons
    x = tf.constant(rng.normal(0, 1, size=(a.batch,) + tuple(m.base_model.input_shape[1:])).astype(np.float32))
    y = tf.constant(rng.normal(0, 1, size=(a.batch, n)).astype(np.float32))
    lc = tf.constant((110_000.0 + rng.normal(0, 500, size=(a.batch, 1))).astype(np.float32))
    ext = tf.constant(rng.normal(0, 200, size=(a.batch, n)).astype(np.float32))
    all_vars = list(m.trainable_variables)

    @tf.function
    def jac_a(x, y, lc, ext):
        with tf.GradientTape(persistent=True) as tape:
            s = forward_terms(m, x, y, lc, ext)
        j = tape.jacobian(s, all_vars, experimental_use_pfor=False)
        return [tf.reshape(t if t is not None else tf.zeros([s.shape[0]] + v.shape.as_list()), [s.shape[0], -1])
                for t, v in zip(j, all_vars)]

    @tf.function
    def jac_b(x, y, lc, ext):
        with tf.GradientTape(persistent=True) as tape:
            s = forward_terms(m, x, y, lc, ext)
        n_t = int(s.shape[0])
        j = for_loop(lambda i: tape.gradient(s, all_vars, output_gradients=tf.one_hot(i, n_t, dtype=s.dtype),
                                             unconnected_gradients=tf.UnconnectedGradients.ZERO),
                     [tf.float32] * len(all_vars), n_t)
        return [tf.reshape(t, [n_t, -1]) for t in j]

    n_t = 1 + len(m._probe_terms)

    @tf.function
    def jac_c(x, y, lc, ext):
        def row(i):
            with tf.GradientTape() as tape:
                s = forward_terms(m, x, y, lc, ext)
            return tape.gradient(s, all_vars, output_gradients=tf.one_hot(i, n_t, dtype=s.dtype),
                                 unconnected_gradients=tf.UnconnectedGradients.ZERO)
        j = for_loop(row, [tf.float32] * len(all_vars), n_t)
        return [tf.reshape(t, [n_t, -1]) for t in j]

    out = {"model": a.model, "batch": a.batch, "n_vars": len(all_vars)}
    ref = None
    for name, fn in (("A", jac_a), ("B", jac_b), ("C", jac_c)):
        cf = fn.get_concrete_function(x, y, lc, ext)
        usum, crossing = scan(cf)
        vals = [t.numpy() for t in fn(x, y, lc, ext)]
        flat = np.concatenate([v.reshape(v.shape[0], -1) for v in vals], axis=1)
        rec = {"unsorted_segment_sum": usum, "while_inputs_from_swappable_calls": crossing, "shape": list(flat.shape)}
        if ref is None:
            ref = flat
        else:
            rec["bitwise_equal_to_A"] = bool(np.array_equal(flat, ref))
            rec["max_abs_diff_to_A"] = float(np.max(np.abs(flat - ref)))
            rec["max_rel_diff_to_A"] = float(np.max(np.abs(flat - ref) / (np.abs(ref) + 1e-30)))
        out[name] = rec
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
