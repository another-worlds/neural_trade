"""How long does a training step of deep.py take, by arm? python speed.py"""
import time

import numpy as np

import deep

tf = deep.start_tf(6000)
D = deep.Market(tf, "binance")
D.tf_gather = lambda A, i: tf.gather(A, tf.constant(np.asarray(i, np.int64))).numpy()
tr = D.anchors(D.m0, D.m0 + 300000)
st = deep.statistics(D, tr)
atr = tf.constant(tr)
rng = tf.random.Generator.from_seed(1)


def bench(name, fn, k=40):
    fn(tf.constant(2))
    t0 = time.time()
    fn(tf.constant(k))
    tf.constant(0.).numpy()
    print(f"{name:34s} {1000 * (time.time() - t0) / k:7.1f} ms per step", flush=True)


sink = tf.Variable(0.)
for tower, arm, width, depth in (("dir", "lin", 64, 2), ("dir", "mix", 64, 2), ("dir", "mix", 48, 1), ("dir", "mix", 96, 3), ("dir", "sym", 64, 2), ("var", "mix", 64, 2)):
    net = deep.Net(tf, tower, arm, width, depth, seed=0, stats=st)

    @tf.function
    def inputs(k):
        for _ in tf.range(k):
            x, ind, lv, ck = net.inputs(D, tf.gather(atr, rng.uniform([deep.B], 0, len(tr), dtype=tf.int64)))
            sink.assign_add(tf.reduce_sum(ind) + (0. if x is None else tf.reduce_sum(x)))

    @tf.function
    def forward(k):
        for _ in tf.range(k):
            sink.assign_add(tf.reduce_sum(net(D, tf.gather(atr, rng.uniform([deep.B], 0, len(tr), dtype=tf.int64)), True)))

    m1 = tf.Variable(tf.zeros_like(net.w))

    @tf.function
    def step(k):
        for _ in tf.range(k):
            with tf.GradientTape() as tape:
                s, n = net.loss(D, tf.gather(atr, rng.uniform([deep.B], 0, len(tr), dtype=tf.int64)), True)
                loss = tf.reduce_sum(s / n)
            m = m1.assign(.9 * m1 + .1 * tape.gradient(loss, net.w))
            net.w.assign_sub(1e-3 * m)

    for nm, fn in (("inputs", inputs), ("forward", forward), ("full step", step)):
        bench(f"{tower} {arm} {width}x{depth} {nm}", fn)
    print("   weights", sum(net.sizes), "loss finite", bool(np.isfinite(net.loss(D, atr[:4096])[0].numpy()).all()), flush=True)
