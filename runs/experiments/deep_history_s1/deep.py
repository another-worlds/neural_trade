"""deep_history_s1: a multi-scale network trained on years of minutes, with all data on the GPU.

Two separate towers, each trained and stopped on its own proper loss:
  dir   logits of P(close[t+h] > close[t]), h = 10, 15, 20, 60, 240 minutes; cross-entropy outside a 5 bps deadband
  var   ln of the per-minute variance over the next h minutes; QLIKE against the realised variance
Arms:
  lin   a linear layer on static features (dir: 19 indicators; var: 11 log variances and the clock)
  deep  the same linear layer + a network whose last layer starts at zero: per scale (1, 5, 30 minutes, 60 steps each, so
        1 h, 5 h and 30 h back) four convolutions that shorten the series 60 -> 30 -> 15 -> 8; the three summaries and the
        static features meet in two dense layers
  sym   (dir only) deep made odd: f(x) - f(mirror x), the mirror flips every signed input; no drift can be learned
Weights: AdamW, warm-up and cosine, exponential average of the weights; the served weights are the average with the lowest
validation loss (mean over h <= 20) on a block between training and test.

Run through a plan file:  python deep.py plan.json   (rows already in <out>/done.jsonl are skipped)
plan: {"out": dir, "mem_mb": 4500, "markets": [...], "jobs": [{"key", "tower", "arm", "seed", "train": [market, m0, m1],
"val": [market, m0, m1], "tests": {name: [market, m0, m1, stride]}, "init": key or null, "steps", "lr", "width", ...}]}
Times are minutes since 1970 (UTC); a range is half-open.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

DATA = Path("D:/Разобрать/nt/nt_hyp_data/deep")
H = np.array([10, 15, 20, 60, 240])
SCALES, STEPS = (1, 5, 30), 60
HW = np.array([1, 1, 1, .5, .25], np.float32)              # weights of the horizons in the training loss
SIGN_S = np.array([-1, 1, 1, -1, 1, -1], np.float32)
SIGN_IND = np.array([-1] * 17 + [1, 1], np.float32)
DEADBAND = 5e-4
B = 4096


def start_tf(mem_mb):
    import neural_trade  # noqa: F401  (puts the CUDA DLLs on PATH)
    import tensorflow as tf
    g = tf.config.list_physical_devices("GPU")
    if not g:
        raise RuntimeError("no GPU")
    tf.config.set_logical_device_configuration(g[0], [tf.config.LogicalDeviceConfiguration(memory_limit=int(mem_mb))])
    return tf


class Market:
    def __init__(self, tf, name):
        d = DATA / name
        with tf.device("/GPU:0"):
            put = lambda k: tf.constant(np.load(d / f"{k}.npy"))  # noqa: E731
            self.s = {s: put(f"s{s}") for s in SCALES}
            self.ref, self.ind, self.lvar, self.clock = put("ref"), put("ind"), put("lvar"), put("clock")
            self.fut, self.futrv = put("fut"), put("futrv")
        self.ok, self.minute = np.load(d / "ok.npy"), np.load(d / "minute.npy")
        self.m0 = int(self.minute[0])

    def anchors(self, m0, m1, stride=1):
        a = np.arange(max(m0 - self.m0, 0), min(m1 - self.m0, len(self.ok)), stride)
        return a[self.ok[a]].astype(np.int64)


class Net:
    """One tower. ``static`` / ``seq`` build the inputs on the GPU from anchor rows."""

    def __init__(self, tf, tower, arm, width=48, depth=4, dense=128, drop=0.1, seed=0, stats=None):
        self.tf, self.tower, self.arm = tf, tower, arm
        L = tf.keras.layers
        tf.random.set_seed(seed)
        self.stats = {k: tf.constant(v, tf.float32) for k, v in stats.items()}
        n = len(H)
        self.lin = L.Dense(n, kernel_initializer="zeros", use_bias=arm != "sym")
        self.deep = None
        if arm != "lin":
            init = lambda i: tf.keras.initializers.GlorotUniform(seed=seed * 1000 + i)  # noqa: E731
            q = [0]

            def dn(u, **kw):
                q[0] += 1
                return L.Dense(u, kernel_initializer=init(q[0]), **kw)

            def cv(stride, k):
                q[0] += 1
                return L.Conv1D(width, k, strides=stride, padding="same", activation="gelu", kernel_initializer=init(q[0]))

            xs = [L.Input((STEPS, 6)) for _ in SCALES]
            st = L.Input((37,))
            outs = []
            for x in xs:
                h = dn(width)(x)
                for stride, k in ((1, 5), (2, 5), (2, 3), (2, 3))[:depth]:
                    h = cv(stride, k)(L.LayerNormalization(epsilon=1e-5)(h))
                outs.append(L.Flatten()(L.LayerNormalization(epsilon=1e-5)(h)))
            z = L.Concatenate()(outs + [st])
            z = L.Dropout(drop, seed=seed)(dn(dense, activation="gelu")(z))
            z = L.Dropout(drop, seed=seed + 1)(dn(dense // 2, activation="gelu")(z))
            self.deep = tf.keras.Model(xs + [st], L.Dense(n, kernel_initializer="zeros", use_bias=arm != "sym")(z))
        self.build()

    def build(self):
        self.lin.build((None, 19 if self.tower == "dir" else 18))
        self.vars = list(self.lin.trainable_variables) + (list(self.deep.trainable_variables) if self.deep else [])

    def inputs(self, D, a):
        tf = self.tf
        ref = tf.gather(D.ref, a)
        s, v = ref[:, :1], ref[:, 1:]
        ind = tf.clip_by_value((tf.gather(D.ind, a) - self.stats["ind_m"]) / self.stats["ind_s"], -4., 4.)
        lv = tf.clip_by_value((tf.gather(D.lvar, a) - self.stats["lvar_m"]) / self.stats["lvar_s"], -5., 5.)
        ck = tf.gather(D.clock, a)
        xs = []
        if self.deep is not None:
            for sc in SCALES:
                k = tf.range(STEPS - 1, -1, -1, dtype=tf.int64) * sc
                x = tf.gather(D.s[sc], a[:, None] - k[None, :])
                q = s * math.sqrt(sc)
                xs.append(tf.stack([tf.clip_by_value(x[..., 0] / q, -8., 8.), tf.math.log(x[..., 1] / (s * s * sc) + .02),
                                    tf.clip_by_value(x[..., 2] / q, 0., 12.), 2. * x[..., 3],
                                    tf.math.log(x[..., 4] / (v * sc) + .02), tf.clip_by_value(x[..., 5] / (v * sc), -6., 6.)], -1))
        return xs, ind, lv, ck

    def __call__(self, D, a, training=False):
        tf = self.tf
        xs, ind, lv, ck = self.inputs(D, a)
        if self.tower == "var":
            z = self.lin(tf.concat([lv, ck], 1))
            return z + self.deep(xs + [tf.concat([ind, lv, ck], 1)], training=training) if self.deep else z
        if self.arm == "sym":
            odd = ind * (SIGN_IND < 0)
            f = self.deep(xs + [tf.concat([ind, lv, ck], 1)], training=training)
            g = self.deep([x * SIGN_S for x in xs] + [tf.concat([ind * SIGN_IND, lv, ck], 1)], training=training)
            return self.lin(odd) + f - g
        z = self.lin(ind)
        return z + self.deep(xs + [tf.concat([ind, lv, ck], 1)], training=training) if self.deep else z

    def loss(self, D, a, training=False):
        """[horizons] mean loss of the batch and the number of rows behind each."""
        tf = self.tf
        z = self(D, a, training)
        if self.tower == "dir":
            y = tf.gather(D.fut, a)
            m = tf.cast(tf.abs(y) > DEADBAND, tf.float32)
            e = tf.nn.sigmoid_cross_entropy_with_logits(labels=tf.cast(y > 0, tf.float32), logits=z) * m
            return tf.reduce_sum(e, 0), tf.reduce_sum(m, 0)
        t = tf.gather(D.futrv, a) * (1e6 / H.astype(np.float32)) + 1e-3
        z = tf.clip_by_value(z, -9., 9.)
        return tf.reduce_sum(z + t * tf.exp(-z), 0), tf.fill([len(H)], tf.cast(tf.shape(z)[0], tf.float32))


def statistics(D, a):
    """Mean and standard deviation of the static features on (a sample of) the training anchors."""
    i = a[np.linspace(0, len(a) - 1, min(len(a), 200000)).astype(int)]
    out = {}
    for k in ("ind", "lvar"):
        x = D.tf_gather(getattr(D, k), i)
        out[k + "_m"], out[k + "_s"] = x.mean(0), x.std(0) + 1e-6
    return out


def train(tf, M, job, store):
    t0 = time.time()
    D, V = M[job["train"][0]], M[job["val"][0]]
    tr, va = D.anchors(*job["train"][1:]), V.anchors(*job["val"][1:], job.get("val_stride", 5))
    init = store[job["init"]] if job.get("init") else None
    st = init["stats"] if init else statistics(D, tr)
    net = Net(tf, job["tower"], job["arm"], job.get("width", 48), job.get("depth", 4), job.get("dense", 128), job.get("drop", 0.1),
              job["seed"], st)
    if init:
        for v, w in zip(net.vars, init["weights"]):
            v.assign(w)
    elif job["tower"] == "var":
        t = D.tf_gather(D.futrv, tr[:: max(len(tr) // 50000, 1)]) * (1e6 / H) + 1e-3
        net.lin.bias.assign(np.log(t.mean(0)).astype(np.float32))
    steps = int(job["steps"])
    lr0, wd, dec = float(job["lr"]), float(job.get("wd", 0.02)), float(job.get("ema", 0.998))
    opt = tf.keras.optimizers.Adam(1e-3, epsilon=1e-7)
    opt._create_all_weights(net.vars)                      # before the graph is traced
    ema = [tf.Variable(v, trainable=False) for v in net.vars]
    it = tf.Variable(0., trainable=False)
    atr, ntr = tf.constant(tr), len(tr)
    rng = tf.random.Generator.from_seed(job["seed"] + 17)
    hw = tf.constant(HW / HW.sum())
    warm = min(100, steps // 5)

    @tf.function
    def run(k):
        for _ in tf.range(k):
            a = tf.gather(atr, rng.uniform([B], 0, ntr, dtype=tf.int64))
            with tf.GradientTape() as tape:
                s, n = net.loss(D, a, True)
                loss = tf.reduce_sum(hw * s / tf.maximum(n, 1.))
            g, _ = tf.clip_by_global_norm(tape.gradient(loss, net.vars), 1.0)
            p = it / steps
            lr = lr0 * tf.minimum(1., (it + 1.) / warm) * (0.01 + 0.99 * 0.5 * (1. + tf.cos(math.pi * p)))
            opt.learning_rate.assign(lr)
            opt.apply_gradients(zip(g, net.vars))
            for v in net.vars:
                if len(v.shape) > 1:
                    v.assign_sub(lr * wd * v)
            it.assign_add(1.)
            d = tf.minimum(dec, (1. + it) / (10. + it))
            for e, v in zip(ema, net.vars):
                e.assign(d * e + (1. - d) * v)

    @tf.function
    def ev(a):
        return net.loss(V, a, False)

    def val_loss():
        s = np.zeros(len(H))
        n = np.zeros(len(H))
        for i in range(0, len(va), B):
            x, m = ev(tf.constant(va[i:i + B]))
            s += x.numpy()
            n += m.numpy()
        return s / np.maximum(n, 1)

    def swap():
        for e, v in zip(ema, net.vars):
            w = v.numpy()
            v.assign(e)
            e.assign(w)

    first = val_loss()
    best, keep, at, path = float(first[:3].mean()), [v.numpy() for v in net.vars], 0, [float(first[:3].mean())]
    chunk = max(steps // int(job.get("evals", 25)), 10)
    done, bad = 0, 0
    while done < steps:
        k = min(chunk, steps - done)
        run(tf.constant(k))
        done += k
        swap()
        v = val_loss()
        cur = float(v[:3].mean())
        path.append(cur)
        if not np.isfinite(cur):
            raise RuntimeError("the validation loss is not finite")
        if cur < best - 1e-7:
            best, keep, at, bad = cur, [x.numpy() for x in net.vars], done, 0
        else:
            bad += 1
        swap()
        if bad >= int(job.get("patience", 8)):
            break
    for v, w in zip(net.vars, keep):
        v.assign(w)

    out = {}
    for name, (mk, m0, m1, stride) in job["tests"].items():
        T = M[mk]
        a = T.anchors(m0, m1, stride)
        fn = tf.function(lambda x, T=T: net(T, x, False))
        z = np.concatenate([fn(tf.constant(a[i:i + B])).numpy() for i in range(0, len(a), B)]) if len(a) else np.zeros((0, len(H)))
        out[name] = (T.minute[a], z.astype(np.float32))
    info = dict(key=job["key"], tower=job["tower"], arm=job["arm"], seed=job["seed"], n_train=int(ntr), n_val=len(va), steps=done, best_step=at,
                best_val=best, first_val=path[0], val_path=[round(x, 6) for x in path], params=int(sum(np.prod(v.shape) for v in net.vars)),
                seconds=round(time.time() - t0, 1))
    return dict(weights=keep, stats=st), out, info


def main(plan_file):
    plan = json.load(open(plan_file, encoding="utf-8"))
    out = Path(plan["out"])
    out.mkdir(parents=True, exist_ok=True)
    log = out / "done.jsonl"
    have = {json.loads(ln)["key"] for ln in open(log, encoding="utf-8")} if log.exists() else set()
    todo = [j for j in plan["jobs"] if j["key"] not in have]
    print(f"{len(plan['jobs'])} jobs, {len(todo)} to do", flush=True)
    if not todo:
        return
    tf = start_tf(plan.get("mem_mb", 4500))
    M = {}
    for name in sorted({x[0] for j in todo for x in [j["train"], j["val"], *j["tests"].values()]}):
        M[name] = Market(tf, name)
        M[name].tf_gather = lambda A, i: tf.gather(A, tf.constant(np.asarray(i, np.int64))).numpy()
    print("markets on the GPU:", {k: len(m.ok) for k, m in M.items()}, flush=True)
    store, wdir = {}, out / "weights"
    wdir.mkdir(exist_ok=True)

    class Store(dict):
        def __missing__(self, k):
            with np.load(wdir / f"{k}.npz") as z:
                self[k] = dict(weights=[z[f"w{i}"] for i in range(sum(q.startswith("w") for q in z.files))],
                               stats={q[2:]: z[q] for q in z.files if q.startswith("s_")})
            return self[k]

    store = Store()
    stop = Path(plan["out"]) / "STOP"
    t0 = time.time()
    for n, job in enumerate(todo):
        if stop.exists():
            print("STOP file: leaving", flush=True)
            break
        res, preds, info = train(tf, M, job, store)
        if job.get("keep"):
            store[job["key"]] = res
            np.savez(wdir / f"{job['key']}.npz", **{f"w{i}": w for i, w in enumerate(res["weights"])}, **{f"s_{k}": v for k, v in res["stats"].items()})
        for name, (mi, z) in preds.items():
            np.savez(out / f"{job['key']}__{name}.npz", minute=mi, z=z)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(info) + "\n")
        print(f"[{n + 1}/{len(todo)}, {time.time() - t0:.0f} s] {info['key']}: n {info['n_train']}, best at step {info['best_step']}/{info['steps']}, "
              f"val {info['first_val']:.5f} -> {info['best_val']:.5f}, {info['seconds']} s, {info['params']} weights", flush=True)
        tf.keras.backend.clear_session()


if __name__ == "__main__":
    main(sys.argv[1])
