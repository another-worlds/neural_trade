"""seriesnet_s1: SeriesNet, a small network whose indicators live on the whole series. numpy, gradients written out.

Two disjoint parts that share nothing but the filter bank (bank.py), each trained on its own proper loss and stopped by
that loss on the validation block:

DirNet (P(up) per horizon). D indicators with LEARNABLE periods, read from the bank by interpolation in log period:
  RSI, normalised distance to an EMA, Bollinger position, money flow, stochastic position, a volatility ratio.
  Each is standardised on the training block (at the current periods, no gradient), clipped at 4, and then
  logit_h = b_h + x w_h + sum_k c_hk (x A_k)(x B_k): a linear part plus K learned PRODUCTS of indicator mixtures.
  `products` 0 gives the linear model; `learn_periods` False freezes the textbook periods.
VarNet (sigma per horizon). ln sigma_h^2 = linear in ln EMA_P(r^2) and ln EMA_P(Parkinson) at LEARNABLE periods, volume,
  hour and weekend, plus an optional small tanh layer that starts at zero. Loss `rv`: QLIKE against the realised variance
  of the next h bars; loss `y`: the Gaussian likelihood of the single move, which is what the project's network trains on.

Everything is in returns relative to the decision bar's close. No bar after the decision bar enters an input (bank.py).
`python seriesnet.py` compares every gradient with finite differences.
"""
import math

import numpy as np

DIR_INIT = dict(rsi=[7, 14, 28, 55], dist=[7, 14, 28, 55], boll=[10, 20, 40], flow=[14, 28, 60], stoch=[14, 28, 60],
                va=[15, 60], vb=[240, 1440])            # va / vb: the two periods of a volatility ratio
DIR_CH = ("up", "dn", "dist", "std", "rv", "vol", "svol", "stoch")
VAR_INIT = dict(rv=[4, 15, 60, 240, 1440], pk=[4, 15, 60, 240], vol=[15, 240])
CLIP, EPS = 4.0, 1e-12


class Rows:
    """The bank's rows at a set of anchors: {channel: [n, K] float32}."""

    def __init__(self, bank, anchors, periods, channels):
        self.g0, self.dg, self.K = float(np.log(periods[0])), float(np.log(periods[1] / periods[0])), len(periods)
        self.A = {c: np.asarray(bank[c][anchors], np.float32) for c in channels}
        self.n = len(anchors)

    def hat(self, theta):
        """(W, dW/dtheta): [K, M] hat-function weights of the M log periods, and their derivative."""
        x = (np.asarray(theta, np.float64) - self.g0) / self.dg
        d = x[None, :] - np.arange(self.K)[:, None]
        on = np.abs(d) < 1.0
        return (np.where(on, 1.0 - np.abs(d), 0.0).astype(np.float32),
                np.where(on, -np.where(d >= 0, 1.0, -1.0) / self.dg, 0.0).astype(np.float32))

    def read(self, ch, theta, idx=None, grad=False):
        A = self.A[ch] if idx is None else self.A[ch][idx]
        W, dW = self.hat(theta)
        return (A @ W, A @ dW) if grad else A @ W


class Adam:
    def __init__(self, params, lrs):
        self.p, self.lr, self.t = params, lrs, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, g):
        self.t += 1
        gn = math.sqrt(sum(float(np.sum(x * x)) for x in g.values()))
        s = 5.0 / gn if gn > 5.0 else 1.0
        c1, c2 = 1 - 0.9 ** self.t, 1 - 0.999 ** self.t
        for k, x in g.items():
            x = x * s
            self.m[k] = 0.9 * self.m[k] + 0.1 * x
            self.v[k] = 0.999 * self.v[k] + 0.001 * x * x
            self.p[k] -= (self.lr[k] * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + 1e-8)).astype(self.p[k].dtype)


class DirNet:
    channels = DIR_CH

    def __init__(self, n_h, products=6, learn_periods=True, seed=0, dtype=np.float32, init=None):
        r = np.random.default_rng(seed)
        self.init = dict(init or DIR_INIT)
        self.p = {"th_" + k: np.log(np.array(v, dtype)) for k, v in self.init.items()}
        self.D = sum(len(self.init[k]) for k in ("rsi", "dist", "boll", "flow", "stoch", "va"))
        self.K, self.learn = products, learn_periods
        self.p["w"], self.p["b"] = np.zeros((self.D, n_h), dtype), np.zeros(n_h, dtype)
        if products:
            s = 0.3 / math.sqrt(self.D)
            self.p["A"] = r.normal(0, s, (self.D, products)).astype(dtype)
            self.p["B"] = r.normal(0, s, (self.D, products)).astype(dtype)
            self.p["c"] = r.normal(0, 0.1, (products, n_h)).astype(dtype)
        self.mu, self.sd = np.zeros(self.D, dtype), np.ones(self.D, dtype)
        self.lo, self.hi = math.log(2.5), math.log(2000.0)

    def names(self):
        out = [f"{k}({np.exp(v):.0f})" for k in ("rsi", "dist", "boll", "flow", "stoch") for v in self.p["th_" + k]]
        return out + [f"vol {np.exp(a):.0f}/{np.exp(b):.0f}" for a, b in zip(self.p["th_va"], self.p["th_vb"])]

    def raw(self, R, idx=None, grad=False):
        """[n, D] indicators; with ``grad`` also {theta: [n, M] d raw / d theta} for the columns each period owns."""
        t = {k: self.p["th_" + k] for k in self.init}
        cols, d = [], {}
        rd = lambda ch, k: R.read(ch, t[k], idx, True) if grad else (R.read(ch, t[k], idx), None)  # noqa: E731
        (u, du), (n, dn) = rd("up", "rsi"), rd("dn", "rsi")
        s = u + n + EPS
        cols.append((u - n) / s)
        if grad:
            d["rsi"] = 2.0 * (du * n - u * dn) / (s * s)
        (q, dq), (v, dv) = rd("dist", "dist"), rd("rv", "dist")
        P = np.exp(t["dist"])
        s = np.sqrt(v * P + EPS)
        cols.append(q / s)
        if grad:
            d["dist"] = dq / s - q * (dv * P + v * P) / (2.0 * s * s * s)
        (q, dq), (v, dv) = rd("dist", "boll"), rd("std", "boll")
        s = v + 1e-7
        cols.append(q / s)
        if grad:
            d["boll"] = dq / s - q * dv / (s * s)
        (q, dq), (v, dv) = rd("svol", "flow"), rd("vol", "flow")
        s = v + 1e-6
        cols.append(q / s)
        if grad:
            d["flow"] = dq / s - q * dv / (s * s)
        q, dq = rd("stoch", "stoch")
        cols.append(q)
        if grad:
            d["stoch"] = dq
        (a, da), (b, db) = rd("rv", "va"), rd("rv", "vb")
        cols.append(np.log(a + EPS) - np.log(b + EPS))
        if grad:
            d["va"], d["vb"] = da / (a + EPS), -db / (b + EPS)
        x = np.concatenate(cols, axis=1)
        return (x, d) if grad else x

    def restandardise(self, R):
        x = self.raw(R).astype(np.float64)
        self.mu, self.sd = x.mean(0).astype(np.float32), (x.std(0) + 1e-6).astype(np.float32)

    def forward(self, x):
        z = x @ self.p["w"] + self.p["b"]
        if self.K:
            z = z + ((x @ self.p["A"]) * (x @ self.p["B"])) @ self.p["c"]
        return z

    def out(self, R, idx=None):
        return self.forward(np.clip((self.raw(R, idx) - self.mu) / self.sd, -CLIP, CLIP))

    def loss_grad(self, R, idx, T, l2):
        """``T`` = (y in {0, 1}, mask) of the batch rows. Masked binary cross-entropy + l2, and its gradient."""
        y, m = T[0][idx], T[1][idx]
        rw, d = self.raw(R, idx, True)
        x0 = (rw - self.mu) / self.sd
        x = np.clip(x0, -CLIP, CLIP)
        z = self.forward(x)
        n = max(float(m.sum()), 1.0)
        L = float(np.sum((np.logaddexp(0.0, z) - y * z) * m)) / n
        g = (1.0 / (1.0 + np.exp(-z)) - y) * m / n
        p, G = self.p, {}
        G["w"], G["b"] = x.T @ g + 2 * l2 * p["w"], g.sum(0)
        L += l2 * float(np.sum(p["w"] ** 2))
        gx = g @ p["w"].T
        if self.K:
            a, b = x @ p["A"], x @ p["B"]
            gp = g @ p["c"].T
            ga, gb = gp * b, gp * a
            G["c"] = (a * b).T @ g + 2 * l2 * p["c"]
            G["A"], G["B"] = x.T @ ga + 2 * l2 * p["A"], x.T @ gb + 2 * l2 * p["B"]
            gx = gx + ga @ p["A"].T + gb @ p["B"].T
            L += l2 * float(np.sum(p["A"] ** 2) + np.sum(p["B"] ** 2) + np.sum(p["c"] ** 2))
        if self.learn:
            gr = gx * (np.abs(x0) < CLIP) / self.sd
            j = 0
            for k in ("rsi", "dist", "boll", "flow", "stoch", "va"):
                M = len(self.init[k])
                G["th_" + k] = (gr[:, j:j + M] * d[k]).sum(0)
                if k == "va":
                    G["th_vb"] = (gr[:, j:j + M] * d["vb"]).sum(0)
                j += M
        return L, G

    def val_loss(self, R, T):
        z = self.out(R)
        return float(np.sum((np.logaddexp(0.0, z) - T[0] * z) * T[1]) / T[1].sum())


class VarNet:
    channels = ("rv", "pk", "vol")

    def __init__(self, n_h, learn_periods=True, hidden=0, seed=0, use=("rv", "pk", "vol"), n_extra=0, dtype=np.float32, init=None):
        r = np.random.default_rng(seed)
        self.init = {k: v for k, v in (init or VAR_INIT).items() if k in use}
        self.p = {"th_" + k: np.log(np.array(v, dtype)) for k, v in self.init.items()}
        self.D, self.E, self.H, self.learn = sum(len(v) for v in self.init.values()), n_extra, hidden, learn_periods
        self.p["w"], self.p["b"] = np.zeros((self.D + n_extra, n_h), dtype), np.zeros(n_h, dtype)
        if hidden:
            self.p["U"] = r.normal(0, 1.0 / math.sqrt(self.D + n_extra), (self.D + n_extra, hidden)).astype(dtype)
            self.p["u0"] = r.normal(0, 0.5, hidden).astype(dtype)
            self.p["V"] = np.zeros((hidden, n_h), dtype)
        self.mu, self.sd = np.zeros(self.D, dtype), np.ones(self.D, dtype)
        self.lo, self.hi = math.log(2.0), math.log(2800.0)

    def raw(self, R, idx=None, grad=False):
        cols, d = [], {}
        for k in self.init:
            e = 1e-3 if k == "vol" else EPS
            if grad:
                v, dv = R.read(k, self.p["th_" + k], idx, True)
                d[k] = dv / (v + e)
            else:
                v = R.read(k, self.p["th_" + k], idx)
            cols.append(np.log(v + e))
        x = np.concatenate(cols, axis=1)
        return (x, d) if grad else x

    restandardise = DirNet.restandardise

    def _x(self, raw, ex):
        x = (raw - self.mu) / self.sd
        return x if ex is None else np.concatenate([x, ex], axis=1)

    def forward(self, x):
        z = x @ self.p["w"] + self.p["b"]
        if self.H:
            z = z + np.tanh(np.clip(x, -CLIP, CLIP) @ self.p["U"] + self.p["u0"]) @ self.p["V"]
        return z

    def out(self, R, ex=None):
        return self.forward(self._x(self.raw(R), ex))

    def loss_grad(self, R, idx, T, l2):
        """``T`` = (target variance, extra regressors). QLIKE: mean of lv + t exp(-lv)."""
        t, ex = T[0][idx], None if T[1] is None else T[1][idx]
        rw, d = self.raw(R, idx, True)
        x = self._x(rw, ex)
        z = self.forward(x)
        e = t * np.exp(-np.clip(z, -30.0, 5.0))
        L = float(np.mean(z + e))
        g = (1.0 - e) / z.size
        p, G = self.p, {}
        G["w"], G["b"] = x.T @ g + 2 * l2 * p["w"], g.sum(0)
        L += l2 * float(np.sum(p["w"] ** 2))
        gx = g @ p["w"].T
        if self.H:
            xc = np.clip(x, -CLIP, CLIP)
            h = np.tanh(xc @ p["U"] + p["u0"])
            gh = (g @ p["V"].T) * (1 - h * h)
            G["V"], G["U"], G["u0"] = h.T @ g + 2 * l2 * p["V"], xc.T @ gh + 2 * l2 * p["U"], gh.sum(0)
            gx = gx + (gh @ p["U"].T) * (np.abs(x) < CLIP)
            L += l2 * float(np.sum(p["U"] ** 2) + np.sum(p["V"] ** 2))
        if self.learn:
            j = 0
            for k in self.init:
                M = len(self.init[k])
                G["th_" + k] = (gx[:, j:j + M] / self.sd[j:j + M] * d[k]).sum(0)
                j += M
        return L, G

    def val_loss(self, R, T):
        z = self.out(R, T[1])
        return float(np.mean(z + T[0] * np.exp(-np.clip(z, -30.0, 5.0))))


def fit(net, Rtr, Ttr, Rva, Tva, *, lr=0.01, lr_theta=0.03, batch=2048, epochs=80, patience=12, l2=1e-3, seed=0):
    """Adam with two learning rates; the epoch with the best validation loss is kept (epoch 0 = the untrained net)."""
    opt = Adam(net.p, {k: (lr_theta if k.startswith("th_") else lr) for k in net.p})
    r = np.random.default_rng(seed + 7)
    net.restandardise(Rtr)
    keep = lambda: ({k: v.copy() for k, v in net.p.items()}, net.mu.copy(), net.sd.copy())  # noqa: E731
    hist = [net.val_loss(Rva, Tva)]
    best, state, wait, path = hist[0], keep(), 0, []
    for _ in range(epochs):
        perm = r.permutation(Rtr.n)
        for i in range(0, Rtr.n - batch + 1, batch):
            _, g = net.loss_grad(Rtr, perm[i:i + batch], Ttr, l2)
            opt.step(g)
            for k in net.p:
                if k.startswith("th_"):
                    np.clip(net.p[k], net.lo, net.hi, out=net.p[k])
        net.restandardise(Rtr)
        v = net.val_loss(Rva, Tva)
        hist.append(v)
        path.append({k[3:]: np.exp(x).round(1).tolist() for k, x in net.p.items() if k.startswith("th_")})
        if v < best - 1e-7:
            best, state, wait = v, keep(), 0
        else:
            wait += 1
            if wait >= patience:
                break
    net.p, net.mu, net.sd = state
    return dict(best_val=best, best_epoch=int(np.argmin(hist)), epochs=len(hist) - 1, val_hist=[round(h, 6) for h in hist],
                periods_last=path[-1] if path else {})


def dir_targets(y, deadband=5e-4):
    return (y > 0).astype(np.float32), (np.abs(y) > deadband).astype(np.float32)


def gradient_check():
    from bank import CHANNELS, grid
    r, P = np.random.default_rng(3), grid()
    n = 400
    base = {c: np.abs(r.normal(1, .3, (n, len(P)))).cumsum(1) * .05 + .2 for c in CHANNELS}
    base["dist"], base["svol"], base["stoch"] = (r.normal(0, .3, (n, len(P))).cumsum(1) * .2 for _ in range(3))

    class R64(Rows):
        def __init__(self):
            self.g0, self.dg, self.K, self.n = float(np.log(P[0])), float(np.log(P[1] / P[0])), len(P), n
            self.A = base

        def hat(self, theta):
            x = (np.asarray(theta, np.float64) - self.g0) / self.dg
            d = x[None, :] - np.arange(self.K)[:, None]
            on = np.abs(d) < 1.0
            return np.where(on, 1.0 - np.abs(d), 0.0), np.where(on, -np.where(d >= 0, 1.0, -1.0) / self.dg, 0.0)

    R, idx = R64(), np.arange(n)
    y = r.normal(0, 1e-3, (n, 3))
    worst = {}
    for name, net, T in (("DirNet", DirNet(3, 5, True, 1, np.float64), tuple(a.astype(float) for a in dir_targets(y))),
                         ("VarNet", VarNet(3, True, 7, 1, n_extra=4, dtype=np.float64), (y ** 2 * 1e6 + .1, r.normal(0, 1, (n, 4))))):
        for k in net.p:
            net.p[k] = net.p[k] + r.normal(0, .05, net.p[k].shape)
        net.restandardise(R)
        _, G = net.loss_grad(R, idx, T, 1e-3)
        assert set(G) == set(net.p), set(net.p) ^ set(G)
        for k in net.p:
            it = np.ndindex(net.p[k].shape)
            for j, q in enumerate(it):
                if j % 7 and not k.startswith("th_"):
                    continue
                e, o = 1e-5, net.p[k][q]
                net.p[k][q] = o + e
                a = net.loss_grad(R, idx, T, 1e-3)[0]
                net.p[k][q] = o - e
                b = net.loss_grad(R, idx, T, 1e-3)[0]
                net.p[k][q] = o
                num = (a - b) / (2 * e)
                err = abs(num - G[k][q]) / (abs(num) + abs(G[k][q]) + 1e-7)
                worst[f"{name}.{k}"] = max(worst.get(f"{name}.{k}", 0.0), err)
    return worst


if __name__ == "__main__":
    w = gradient_check()
    print("largest relative gradient error per parameter (finite differences):")
    print("  " + "  ".join(f"{k} {v:.1e}" for k, v in w.items()))
    print("OK" if max(w.values()) < 1e-3 else "MISMATCH")
