"""deep_history_s1: a multi-scale network trained on years of minutes, with all data on the GPU.

Two separate towers, each trained and stopped on its own proper loss:
  dir   logits of P(close[t+h] > close[t]), h = 10, 15, 20, 60, 240 minutes; cross-entropy outside a 5 bps deadband
  var   ln of the per-minute variance over the next h minutes; QLIKE against the realised variance
Arms:
  lin   a linear layer on static features (dir: 19 indicators; var: 11 log variances and the clock)
  wide  lin + a linear layer on the sequences the mixer reads: more inputs, no depth
  mix   the same linear layer + a mixer network whose last layer starts at zero, on three scales (1, 5, 30 minutes, 60 steps
        each, so 1 h, 5 h and 30 h back) cut into patches of 5 steps, and the static features
  sym   (dir only) mix made odd: f(x) - f(mirror x), the mirror flips every signed input; no drift can be learned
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
from scipy.optimize import minimize_scalar

DATA = Path("D:/Разобрать/nt/nt_hyp_data/deep")
H = np.array([10, 15, 20, 60, 240])
SCALES, STEPS = (1, 5, 30), 60
HW = np.array([1, 1, 1, .5, .25], np.float32)              # weights of the horizons in the training loss
SIGN_S = np.array([-1, 1, 1, -1, 1, -1], np.float32)
SIGN_IND = np.array([-1] * 17 + [1, 1], np.float32)
DEADBAND = 5e-4
B = 4096                                                    # rows per evaluation batch


def start_tf(mem_mb):
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "0")       # neural_trade would set it to 1; the seeds are fixed anyway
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
    """One tower; every weight sits in one vector (``self.w``), so an update costs a dozen kernels, not hundreds.

    lin   z = x W + b on the static features.
    wide  lin + a linear layer on the 3 x 60 x 6 sequence inputs: what the sequences add without any depth.
    mix   lin + a mixer: every scale's 60 steps are cut into 12 patches of 5 and embedded (weights per scale), the static features
          make one more token; ``depth`` blocks mix the 37 tokens, then the ``width`` channels; four learned poolings and a dense
          layer lead to an output layer that starts at zero.
    sym   (dir) mix made odd: f(x) - f(mirror x).
    """

    def __init__(self, tf, tower, arm, width=64, depth=2, dense=128, drop=0.1, seed=0, stats=None):
        self.tf, self.tower, self.arm, self.width, self.depth, self.dense, self.drop = tf, tower, arm, width, depth, dense, drop
        self.stats = {k: tf.constant(v, tf.float32) for k, v in stats.items()}
        self.seed, r = seed, np.random.default_rng(seed)
        n, d, T, F = len(H), width, 37, 19 if tower == "dir" else 18
        shapes, init, decay = [], [], []

        def add(shape, scale=None, value=None):
            fan = (shape[-2] + shape[-1]) / 2 if len(shape) > 1 else 1
            v = np.full(shape, value, np.float32) if value is not None else (r.normal(0, (scale or 1.0) / math.sqrt(fan), shape)).astype(np.float32)
            shapes.append(shape), init.append(v.ravel()), decay.append(np.full(v.size, float(len(shape) > 1), np.float32))

        add((F, n), value=0.0), add((n,), value=0.0)                                    # the linear part
        if arm == "wide":
            add((3 * STEPS * 6, n), value=0.0)
        elif arm != "lin":
            add((3, 30, d)), add((1, 36, d), 0.05 * math.sqrt((36 + d) / 2)), add((37, d)), add((d,), value=0.0)
            for _ in range(depth):
                add((d,), value=1.0), add((T, 2 * T)), add((2 * T,), value=0.0), add((2 * T, T), 0.3)
                add((d,), value=1.0), add((d, 2 * d)), add((2 * d,), value=0.0), add((2 * d, d), 0.3)
            add((d,), value=1.0), add((T, 4)), add((4 * d, dense)), add((dense,), value=0.0), add((dense, n), value=0.0)
        self.shapes, self.sizes = shapes, [int(np.prod(q)) for q in shapes]
        self.w = tf.Variable(np.concatenate(init))
        self.decay = tf.constant(np.concatenate(decay))
        # the sequence channels: 0 return, 1 variance, 2 range, 3 place, 4 volume, 5 signed volume (see prep.py)
        self.is_log = tf.constant(np.array([0, 1, 0, 0, 1, 0], bool))
        self.lo, self.hi = tf.constant(np.array([-8, 0, 0, -2, 0, -6], np.float32)), tf.constant(np.array([8, 1e9, 12, 2, 1e9, 6], np.float32))
        self.sc = tf.constant(np.array(SCALES, np.float32)[None, :])
        k = np.arange(STEPS - 1, -1, -1)
        self.back = [tf.constant((k * c)[None, :].astype(np.int64)) for c in SCALES]

    def norm(self, x, g):
        tf = self.tf
        x = x - tf.reduce_mean(x, -1, keepdims=True)
        return x * tf.math.rsqrt(tf.reduce_mean(x * x, -1, keepdims=True) + 1e-5) * g

    def inputs(self, D, a):
        tf = self.tf
        ind = tf.clip_by_value((tf.gather(D.ind, a) - self.stats["ind_m"]) / self.stats["ind_s"], -4., 4.)
        lv = tf.clip_by_value((tf.gather(D.lvar, a) - self.stats["lvar_m"]) / self.stats["lvar_s"], -5., 5.)
        ck, x = tf.gather(D.clock, a), None
        if self.arm != "lin":
            ref = tf.gather(D.ref, a)
            x = tf.stack([tf.gather(D.s[c], a[:, None] + (-k)) for c, k in zip(SCALES, self.back)], 1)           # [n, 3, 60, 6]
            q, v = ref[:, :1] * tf.sqrt(self.sc), ref[:, 1:] * self.sc
            x = x / tf.stack([q, q * q, q, tf.fill(tf.shape(q), 0.5), v, v], -1)[:, :, None, :]
            x = tf.where(self.is_log, tf.math.log(tf.maximum(x, 0.) + .02), tf.clip_by_value(x, self.lo, self.hi))
        return x, ind, lv, ck

    def mixer(self, P, x, st, training):
        tf, d, T = self.tf, self.width, 37
        act = lambda z: z * tf.sigmoid(z)  # noqa: E731
        drop = (lambda z: tf.nn.dropout(z, self.drop)) if training and self.drop else (lambda z: z)
        x = tf.reshape(tf.transpose(x, [1, 0, 2, 3]), [3, -1, 30])                        # [scale, n * 12, 5 steps x 6]
        x = tf.reshape(tf.transpose(tf.reshape(tf.matmul(x, next(P)), [3, -1, 12, d]), [1, 0, 2, 3]), [-1, 36, d]) + next(P)
        x = tf.concat([x, (st @ next(P) + next(P))[:, None, :]], 1)
        for _ in range(self.depth):
            h = tf.reshape(tf.transpose(self.norm(x, next(P)), [0, 2, 1]), [-1, T])
            h = act(h @ next(P) + next(P)) @ next(P)
            x = x + tf.transpose(tf.reshape(h, [-1, d, T]), [0, 2, 1])
            h = tf.reshape(self.norm(x, next(P)), [-1, d])
            h = drop(act(h @ next(P) + next(P))) @ next(P)
            x = x + tf.reshape(h, [-1, T, d])
        h = tf.reshape(tf.transpose(self.norm(x, next(P)), [0, 2, 1]), [-1, T]) @ next(P)
        h = drop(act(tf.reshape(h, [-1, 4 * d]) @ next(P) + next(P)))
        return h @ next(P)

    def __call__(self, D, a, training=False):
        tf = self.tf
        W = [tf.reshape(p, q) for p, q in zip(tf.split(self.w, self.sizes), self.shapes)]
        x, ind, lv, ck = self.inputs(D, a)
        if self.arm == "wide":
            st = ind if self.tower == "dir" else tf.concat([lv, ck], 1)
            return st @ W[0] + W[1] + tf.reshape(x, [-1, 3 * STEPS * 6]) @ W[2]
        if self.tower == "var":
            z = tf.concat([lv, ck], 1) @ W[0] + W[1]
            return z if x is None else z + self.mixer(iter(W[2:]), x, tf.concat([ind, lv, ck], 1), training)
        if self.arm == "sym":
            f = self.mixer(iter(W[2:]), x, tf.concat([ind, lv, ck], 1), training)
            g = self.mixer(iter(W[2:]), x * SIGN_S, tf.concat([ind * SIGN_IND, lv, ck], 1), training)
            return (ind * (SIGN_IND < 0)) @ W[0] + f - g
        z = ind @ W[0] + W[1]
        return z if x is None else z + self.mixer(iter(W[2:]), x, tf.concat([ind, lv, ck], 1), training)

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
    net = Net(tf, job["tower"], job["arm"], job.get("width", 64), job.get("depth", 2), job.get("dense", 128), job.get("drop", 0.1), job["seed"], st)
    if init:
        net.w.assign(init["w"])
    elif job["tower"] == "var":
        t = D.tf_gather(D.futrv, tr[:: max(len(tr) // 50000, 1)]) * (1e6 / H) + 1e-3
        w = net.w.numpy()
        w[net.sizes[0]:net.sizes[0] + len(H)] = np.log(t.mean(0))
        net.w.assign(w)
    steps, batch = int(job["steps"]), int(job.get("batch", 2048))
    lr0, wd, dec = float(job["lr"]), float(job.get("wd", 0.02)), float(job.get("ema", 0.998))
    m1, m2 = tf.Variable(tf.zeros_like(net.w), trainable=False), tf.Variable(tf.zeros_like(net.w), trainable=False)
    ema, it = tf.Variable(net.w, trainable=False), tf.Variable(0., trainable=False)
    atr, ntr = tf.constant(tr), len(tr)
    rng = tf.random.Generator.from_seed(job["seed"] + 17)
    hw = tf.constant(HW / HW.sum())
    warm = min(100, steps // 5)

    @tf.function
    def run(k):
        for _ in tf.range(k):
            a = tf.gather(atr, rng.uniform([batch], 0, ntr, dtype=tf.int64))
            with tf.GradientTape() as tape:
                s, n = net.loss(D, a, True)
                loss = tf.reduce_sum(hw * s / tf.maximum(n, 1.))
            g = tape.gradient(loss, net.w)
            g = g / tf.maximum(tf.sqrt(tf.reduce_sum(g * g)), 1.)
            t = it.assign_add(1.)
            lr = lr0 * tf.minimum(1., t / warm) * (0.01 + 0.99 * 0.5 * (1. + tf.cos(math.pi * (t - 1.) / steps)))
            u, v = m1.assign(0.9 * m1 + 0.1 * g), m2.assign(0.999 * m2 + 0.001 * g * g)
            u = u / (1. - tf.pow(0.9, t)) / (tf.sqrt(v / (1. - tf.pow(0.999, t))) + 1e-7)
            w = net.w.assign_sub(lr * (u + wd * net.decay * net.w))
            e = tf.minimum(dec, (1. + t) / (10. + t))
            ema.assign(e * ema + (1. - e) * w)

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

    if job["tower"] == "dir" and job.get("stop") == "scaled":    # judge the shape of the logits, not their confidence: one free scale per horizon
        yv = V.tf_gather(V.fut, va)
        side, big = np.where(yv > 0, 1., -1.), np.abs(yv) > DEADBAND
        zv = tf.function(lambda x: net(V, x, False))

        def val_loss():
            z = np.concatenate([zv(tf.constant(va[i:i + B])).numpy() for i in range(0, len(va), B)]).astype(float) * side
            fit = lambda q: minimize_scalar(lambda u: float(np.mean(np.logaddexp(0., -np.exp(u) * q))), bounds=(-7., 4.), method="bounded").fun  # noqa: E731
            return np.array([min(fit(z[big[:, i], i]), math.log(2.)) for i in range(len(H))])

    def swap():
        w = net.w.numpy()
        net.w.assign(ema)
        ema.assign(w)

    first = val_loss()
    best, keep, at, path = float(first[:3].mean()), net.w.numpy(), 0, [float(first[:3].mean())]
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
            best, keep, at, bad = cur, net.w.numpy(), done, 0
        else:
            bad += 1
        swap()
        if bad >= int(job.get("patience", 8)):
            break
    net.w.assign(keep)

    out = {}
    for name, (mk, m0, m1, stride) in job["tests"].items():
        T = M[mk]
        a = T.anchors(m0, m1, stride)
        fn = tf.function(lambda x, T=T: net(T, x, False))
        z = np.concatenate([fn(tf.constant(a[i:i + B])).numpy() for i in range(0, len(a), B)]) if len(a) else np.zeros((0, len(H)))
        out[name] = (T.minute[a], z.astype(np.float32))
    info = dict(key=job["key"], tower=job["tower"], arm=job["arm"], seed=job["seed"], n_train=int(ntr), n_val=len(va), steps=done, best_step=at,
                best_val=best, first_val=path[0], val_path=[round(x, 6) for x in path], params=int(sum(net.sizes)),
                seconds=round(time.time() - t0, 1))
    return dict(w=keep, stats=st), out, info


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
                self[k] = dict(w=z["w"], stats={q[2:]: z[q] for q in z.files if q.startswith("s_")})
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
            np.savez(wdir / f"{job['key']}.npz", w=res["w"], **{f"s_{k}": v for k, v in res["stats"].items()})
        for name, (mi, z) in preds.items():
            np.savez(out / f"{job['key']}__{name}.npz", minute=mi, z=z)
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(info) + "\n")
        print(f"[{n + 1}/{len(todo)}, {time.time() - t0:.0f} s] {info['key']}: n {info['n_train']}, best at step {info['best_step']}/{info['steps']}, "
              f"val {info['first_val']:.5f} -> {info['best_val']:.5f}, {info['seconds']} s, {info['params']} weights", flush=True)
        tf.keras.backend.clear_session()


if __name__ == "__main__":
    main(sys.argv[1])
