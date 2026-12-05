"""NT-337: does Grappler's arithmetic optimizer turn a chain of float32 adds into one AddN (AddOpsRewrite)?

A chain t = ((a + b) + c) + d of scalars whose intermediate sums have one consumer each. With the rewrite on, the
optimized graph (dumped by the meta optimizer, TF_DUMP_GRAPH_PREFIX + TF_CPP_VMODULE=meta_optimizer=4) should hold one
AddN of the four inputs; with it off, the three AddV2 nodes as written. Prints the op types around the result.
Run: python addops_rewrite_probe.py on|off  (with TF_DUMP_GRAPH_PREFIX set to an empty folder)
"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import neural_trade  # noqa: F401,E402
import tensorflow as tf  # noqa: E402

on = sys.argv[1] == "on"
tf.config.optimizer.set_experimental_options({"arithmetic_optimization": on})
v = tf.Variable([1.0, 1e8, -1e8, 3.0], dtype=tf.float32)
s = tf.Variable(1.0, dtype=tf.float32)


@tf.function
def chain_nt337():
    a, b, c, d = v[0] * s, v[1] * s, v[2] * s, v[3] * s
    return ((a + b) + c) + d


print("rewrite", "on" if on else "off", "result", float(chain_nt337().numpy()))
