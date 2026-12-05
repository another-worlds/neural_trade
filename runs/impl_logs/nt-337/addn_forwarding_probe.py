"""NT-337: does TF 2.10's CPU AddN kernel sum in an order that depends on which input buffer it can reuse?

AddN tries to forward (reuse) the buffer of its first input whose reference count is 1 and, when that input is not
input 0, swaps it to the front before summing. If that is so, the float32 sum of the same values depends on whether
the other consumers of an input have already run when AddN runs: a run-time choice, not a graph one.

Values a = 1, b = 1e8, c = -1e8 (float32; the spacing at 1e8 is 8):
  (a + b) + c = 0    the order as written (AddN's Add3: (I0 + I1) + I2)
  (c + b) + a = 1    input 2 forwarded and swapped to the front
Case A: AddN alone: input 0 is free, so the sum is 0.
Case B: a and b each get a second consumer that runs after AddN (a control dependency), so neither buffer is free
        when AddN runs; c is, so AddN forwards input 2 and the sum is 1.
Run: PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python addn_forwarding_probe.py
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import neural_trade  # noqa: F401,E402  (CUDA DLL path, TF_DETERMINISTIC_OPS)
import tensorflow as tf  # noqa: E402

tf.config.optimizer.set_experimental_options({"arithmetic_optimization": False})  # keep the AddN as written
v = tf.Variable([1.0, 1e8, -1e8], dtype=tf.float32)
s = tf.Variable(1.0, dtype=tf.float32)


@tf.function
def case_a():
    a, b, c = v[0] * s, v[1] * s, v[2] * s
    return tf.math.add_n([a, b, c])


@tf.function
def case_b():
    a, b, c = v[0] * s, v[1] * s, v[2] * s
    total = tf.math.add_n([a, b, c])
    with tf.control_dependencies([total]):      # a and b are read again after AddN: their buffers are not free
        later = a * 2.0 + b * 2.0
    return total, later


ra = {float(case_a().numpy()) for _ in range(50)}
rb = {float(case_b()[0].numpy()) for _ in range(50)}
print("TF", tf.__version__)
print("case A (input 0 free):            distinct sums over 50 calls:", sorted(ra))
print("case B (inputs 0, 1 still read):  distinct sums over 50 calls:", sorted(rb))
print("written order (a + b) + c =", float((tf.constant(1.0) + tf.constant(1e8)) + tf.constant(-1e8)))
print("swapped order (c + b) + a =", float((tf.constant(-1e8) + tf.constant(1e8)) + tf.constant(1.0)))
