"""Does a device scope around tf.cond / tf.while_loop reach the ops inside the branch functions? (NT-354 test design)"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import neural_trade  # noqa: F401,E402
import tensorflow as tf  # noqa: E402

v = tf.Variable(0, dtype=tf.int64)


@tf.function
def f(p):
    with tf.device("/CPU:0"):
        a = tf.cond(p, lambda: tf.math.floormod(v, 3), lambda: tf.identity(v))
    b = tf.cond(p, lambda: tf.math.floormod(v, 5), lambda: tf.identity(v))

    def body(i, acc):
        return i + 1, acc + tf.math.floormod(v, 7)

    with tf.device("/CPU:0"):
        _, c = tf.while_loop(lambda i, acc: i < 3, body, (tf.constant(0), tf.constant(0, tf.int64)))
    return a + b + c


cf = f.get_concrete_function(tf.TensorSpec((), tf.bool))
gd = cf.graph.as_graph_def()
for n in gd.node:
    if n.op in ("FloorMod", "If", "StatelessIf", "While", "StatelessWhile"):
        print("top", n.name, n.op, repr(n.device))
for fd in gd.library.function:
    for n in fd.node_def:
        if n.op == "FloorMod":
            print("fn", fd.signature.name, n.name, n.op, repr(n.device))
