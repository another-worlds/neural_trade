"""NT-337: losses.functions._sum_in_order with the rewrite on equals the chain bit for bit, values and gradients.

Random float32 terms (scalars and [B, 1] tensors, 2 to 17 terms, wide magnitudes), each summed three ways:
the eager chain (no Grappler), _sum_in_order in a tf.function with the rewrite on (the pinned cumulative sum), and
_sum_in_order in a tf.function with the rewrite off (the plain chain). Values and the gradient of sum(result) with
respect to each term must be equal bitwise. Also counts the graph ops of one traced sum in each state.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np  # noqa: E402

import neural_trade  # noqa: F401,E402
import tensorflow as tf  # noqa: E402
from neural_trade.losses.functions import _sum_in_order  # noqa: E402

rng = np.random.default_rng(337)
cases = 0
mismatch = 0
for trial in range(300):
    n = int(rng.integers(2, 18))
    shape = () if trial % 2 == 0 else (int(rng.integers(1, 40)), 1)
    vals = [(rng.normal(size=shape) * 10.0 ** rng.integers(-6, 6)).astype(np.float32) for _ in range(n)]
    eager = vals[0]
    for v in vals[1:]:
        eager = np.float32(eager + v) if shape == () else (eager + v).astype(np.float32)
    for on in (True, False):
        tf.config.optimizer.set_experimental_options({"arithmetic_optimization": on})
        vs = [tf.Variable(v) for v in vals]

        @tf.function
        def f():
            with tf.GradientTape() as tape:
                s = _sum_in_order([v * 1.0 for v in vs])
                obj = tf.reduce_sum(s)
            return s, tape.gradient(obj, vs)

        s, grads = f()
        cases += 1
        ok = np.array_equal(np.asarray(s), np.asarray(eager)) and all(
            np.array_equal(np.asarray(g), np.ones(shape, np.float32)) for g in grads)
        mismatch += (not ok)
        if not ok:
            print("MISMATCH", trial, on, n, shape)
tf.config.optimizer.set_experimental_options({"arithmetic_optimization": True})


@tf.function
def three(a, b, c):
    return _sum_in_order([a, b, c])


ops_on = [op.type for op in three.get_concrete_function(*[tf.TensorSpec([], tf.float32)] * 3).graph.get_operations()]
tf.config.optimizer.set_experimental_options({"arithmetic_optimization": False})


@tf.function
def three_off(a, b, c):
    return _sum_in_order([a, b, c])


ops_off = [op.type for op in three_off.get_concrete_function(*[tf.TensorSpec([], tf.float32)] * 3).graph.get_operations()]
print(f"{cases} cases (300 random sums x rewrite on/off): {mismatch} mismatches against the eager chain "
      "(values and gradients, bitwise)")
print("traced ops, rewrite on: ", [t for t in ops_on if t not in ("Placeholder", "Identity", "NoOp")])
print("traced ops, rewrite off:", [t for t in ops_off if t not in ("Placeholder", "Identity", "NoOp")])
