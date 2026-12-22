"""Where does a training step of deep.py spend its time? python speed.py [deterministic 0|1]"""
import os
import sys
import time

DET = sys.argv[1] if len(sys.argv) > 1 else "0"
import neural_trade  # noqa: E402,F401
os.environ["TF_DETERMINISTIC_OPS"] = DET
import numpy as np  # noqa: E402
import deep  # noqa: E402

tf = deep.start_tf(4500)
D = deep.Market(tf, "binance")
D.tf_gather = lambda A, i: tf.gather(A, tf.constant(np.asarray(i, np.int64))).numpy()
tr = D.anchors(D.m0, D.m0 + 300000)
st = deep.statistics(D, tr)
atr = tf.constant(tr)
rng = tf.random.Generator.from_seed(1)


def bench(name, fn, k=30):
    fn(tf.constant(2))
    t0 = time.time()
    fn(tf.constant(k))
    tf.constant(0.).numpy()
    print(f"{name:34s} {1000 * (time.time() - t0) / k:7.1f} ms per step", flush=True)


sink = tf.Variable(0.)


@tf.function
def sample(k):
    for _ in tf.range(k):
        a = tf.gather(atr, rng.uniform([deep.B], 0, len(tr), dtype=tf.int64))
        sink.assign_add(tf.cast(tf.reduce_sum(a) % 7, tf.float32))


bench("random anchors", sample)
for arm, width in (("lin", 0), ("deep", 48), ("deep", 32)):
    net = deep.Net(tf, "dir", arm, width=width or 48, seed=0, stats=st)

    @tf.function
    def inputs(k):
        for _ in tf.range(k):
            a = tf.gather(atr, rng.uniform([deep.B], 0, len(tr), dtype=tf.int64))
            xs, ind, lv, ck = net.inputs(D, a)
            sink.assign_add(tf.reduce_sum(ind) + sum(tf.reduce_sum(x) for x in xs))

    @tf.function
    def forward(k):
        for _ in tf.range(k):
            a = tf.gather(atr, rng.uniform([deep.B], 0, len(tr), dtype=tf.int64))
            sink.assign_add(tf.reduce_sum(net(D, a, True)))

    opt = tf.keras.optimizers.Adam(1e-3)
    opt._create_all_weights(net.vars)

    @tf.function
    def step(k):
        for _ in tf.range(k):
            a = tf.gather(atr, rng.uniform([deep.B], 0, len(tr), dtype=tf.int64))
            with tf.GradientTape() as tape:
                s, n = net.loss(D, a, True)
                loss = tf.reduce_sum(s / n)
            opt.apply_gradients(zip(tape.gradient(loss, net.vars), net.vars))

    for nm, fn in (("inputs", inputs), ("forward", forward), ("full step", step)):
        bench(f"{arm} {width} {nm}", fn)
