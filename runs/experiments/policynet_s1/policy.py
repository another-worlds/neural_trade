"""policynet_s1: a network that learns its indicators on money. numpy, gradients written out.

Every hour it reads D indicators with LEARNABLE periods (from a filter bank computed once on the whole series, as in
seriesnet_s1) and answers with a position between 0 and 1 (spot: no leverage, no shorts):
    p = sigmoid(b + x w + sum_k c_k (x A_k)(x B_k))
Training maximises the annual Sharpe ratio of its own net returns, the 10 bps of every trade included; there is no forecast in
between. Each member of an ensemble sees its own bootstrap of 60-day blocks and is stopped by the blocks it did not see.

Indicators (periods in hours): trend = distance to an EMA over its own noise; rsi; place in the high-low range; return over P
hours in units of slow volatility; ratio of two volatilities; the level of volatility (20 days, not learnable).
`python policy.py` compares the gradients with finite differences.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "seriesnet_s1"))
from bank import ema  # noqa: E402
from seriesnet import Adam, Rows  # noqa: E402

DAY = 24
HOURS_YEAR = 365.25 * DAY
INIT = dict(trend=[1 * DAY, 5 * DAY, 20 * DAY, 50 * DAY, 100 * DAY], rsi=[2 * DAY, 14 * DAY, 28 * DAY], place=[7 * DAY, 28 * DAY, 55 * DAY],
            ret=[4, 1 * DAY, 28 * DAY], va=[1 * DAY, 5 * DAY], vb=[20 * DAY, 60 * DAY])
GROUPS = ("trend", "rsi", "place", "ret", "va")
CHANNELS = ("dist", "v", "up", "dn", "place", "ret")
COST, CLIP, EPS, DELTA = 10e-4, 4.0, 1e-12, 2e-3


def grid(p_min=2.0, p_max=200 * DAY, k=30):
    return np.exp(np.linspace(np.log(p_min), np.log(p_max), k))


def bank(M, periods):
    """{channel: [n, K]} and the volatility level, causal."""
    lc = np.log(M["close"])
    r = np.diff(lc, prepend=lc[0])
    ref, hi, lo = lc - lc[0], pd.Series(M["high"]), pd.Series(M["low"])
    slow = np.sqrt(ema(M["rv"], 90 * DAY) + 1e-10)
    out = {c: np.empty((len(lc), len(periods)), np.float32) for c in CHANNELS}
    for j, p in enumerate(periods):
        out["dist"][:, j] = ref - ema(ref, p)
        out["v"][:, j] = ema(M["rv"], p)
        out["up"][:, j], out["dn"][:, j] = ema(np.maximum(r, 0), p), ema(np.maximum(-r, 0), p)
        w = max(int(round(p)), 2)
        hh, ll = hi.rolling(w, min_periods=1).max().to_numpy(), lo.rolling(w, min_periods=1).min().to_numpy()
        out["place"][:, j] = 2 * np.where(hh > ll, (M["close"] - ll) / np.where(hh > ll, hh - ll, 1.0), 0.5) - 1
        back = np.concatenate([np.full(w, lc[0]), lc[:-w]])[: len(lc)]
        out["ret"][:, j] = (lc - back) / (slow * math.sqrt(w))
    level = (0.5 * np.log(ema(M["rv"], 20 * DAY) * HOURS_YEAR + 1e-10)).astype(np.float32)
    return out, level


class Cols:
    """The bank's rows as columns: an indicator at a period between two grid periods needs only those two columns."""

    def __init__(self, bank_rows, periods):
        self.g0, self.dg, self.K = float(np.log(periods[0])), float(np.log(periods[1] / periods[0])), len(periods)
        self.A = {c: [np.ascontiguousarray(a[:, j], np.float32) for j in range(self.K)] for c, a in bank_rows.items()}
        self.n = len(next(iter(self.A.values()))[0])

    def read(self, ch, theta, idx=None, grad=False):
        A = self.A[ch]
        out, der = np.empty((self.n, len(theta)), np.float32), np.empty((self.n, len(theta)), np.float32) if grad else None
        for m, th in enumerate(theta):
            u = (float(th) - self.g0) / self.dg
            k = min(max(int(u), 0), self.K - 2)
            f = np.float32(u - k)
            d = A[k + 1] - A[k]
            out[:, m] = A[k] + f * d
            if grad:
                der[:, m] = d / np.float32(self.dg)
        return (out, der) if grad else out


class Policy:
    def __init__(self, products=0, learn_periods=True, seed=0, dtype=np.float32, periods=None, lo=2.5, hi=190 * DAY, kind="product"):
        r = np.random.default_rng(seed)
        self.p = {"th_" + k: np.log(np.array(v, dtype)) for k, v in INIT.items()}
        self.D, self.K, self.learn, self.kind = sum(len(INIT[k]) for k in GROUPS) + 1, products, learn_periods, kind
        self.p["w"], self.p["b"] = r.normal(0, 0.05, self.D).astype(dtype), np.zeros(1, dtype)
        if products:
            s = 0.5 / math.sqrt(self.D)
            self.p["A"], self.p["B"] = r.normal(0, s, (self.D, products)).astype(dtype), r.normal(0, s, (self.D, products)).astype(dtype)
            self.p["c"] = r.normal(0, 0.1, products).astype(dtype)
        self.mu, self.sd = np.zeros(self.D, dtype), np.ones(self.D, dtype)
        self.lo, self.hi, self.full = math.log(lo), math.log(hi), 1.0

    def raw(self, R, level, grad=False):
        t = {k: self.p["th_" + k] for k in INIT}
        cols, d = [], {}
        rd = lambda ch, k: R.read(ch, t[k], None, True) if grad else (R.read(ch, t[k]), None)  # noqa: E731
        (q, dq), (v, dv) = rd("dist", "trend"), rd("v", "trend")
        P = np.exp(t["trend"])
        s = np.sqrt(v * P + EPS)
        cols.append(q / s)
        if grad:
            d["trend"] = dq / s - q * (dv * P + v * P) / (2.0 * s * s * s)
        (u, du), (n, dn) = rd("up", "rsi"), rd("dn", "rsi")
        s = u + n + EPS
        cols.append((u - n) / s)
        if grad:
            d["rsi"] = 2.0 * (du * n - u * dn) / (s * s)
        for k in ("place", "ret"):
            q, dq = rd(k, k)
            cols.append(q)
            if grad:
                d[k] = dq
        (a, da), (b, db) = rd("v", "va"), rd("v", "vb")
        cols.append(0.5 * (np.log(a + EPS) - np.log(b + EPS)))
        if grad:
            d["va"], d["vb"] = 0.5 * da / (a + EPS), -0.5 * db / (b + EPS)
        cols.append(level[:, None])
        x = np.concatenate(cols, axis=1)
        return (x, d) if grad else x

    def restandardise(self, R, level):
        x = self.raw(R, level).astype(np.float64)
        self.mu, self.sd = x.mean(0).astype(np.float32), (x.std(0) + 1e-6).astype(np.float32)

    def z(self, x):
        z = x @ self.p["w"] + self.p["b"][0]
        if self.K and self.kind == "tanh":                                          # the control: hidden units without products
            return z + np.tanh(x @ self.p["A"]) @ self.p["c"]
        return z + ((x @ self.p["A"]) * (x @ self.p["B"])) @ self.p["c"] if self.K else z

    def position(self, R, level):
        x = np.clip((self.raw(R, level) - self.mu) / self.sd, -CLIP, CLIP)
        return 1.0 / (1.0 + np.exp(-self.z(x)))

    def loss_grad(self, R, level, r, W, l2):
        """Minus the annual Sharpe ratio of the net returns under the row weights ``W``, + l2, and its gradient."""
        rw, d = self.raw(R, level, True)
        x0 = (rw - self.mu) / self.sd
        x = np.clip(x0, -CLIP, CLIP)
        p = 1.0 / (1.0 + np.exp(-self.z(x)))
        dp = np.diff(p, prepend=p[:1])
        ab = np.sqrt(dp * dp + DELTA * DELTA)
        net = p * r - COST * (ab - DELTA)
        n = W.sum()
        m = float((W * net).sum() / n)
        s2 = float((W * (net - m) ** 2).sum() / n)
        s = math.sqrt(s2) + 1e-9
        k = math.sqrt(HOURS_YEAR)
        L = -k * m / s
        gx = -k * W / n * (1.0 / s - m * (net - m) / (s * s2 + 1e-18))
        sg = dp / ab
        gp = gx * (r - COST * sg)
        gp[:-1] += gx[1:] * COST * sg[1:]
        g = (gp * p * (1.0 - p)).astype(x.dtype)
        P, G = self.p, {}
        G["w"], G["b"] = x.T @ g + 2 * l2 * P["w"], np.array([g.sum()], x.dtype)
        L += l2 * float(np.sum(P["w"] ** 2))
        gxx = g[:, None] * P["w"][None, :]
        if self.K and self.kind == "tanh":
            a = np.tanh(x @ P["A"])
            ga = g[:, None] * P["c"] * (1.0 - a * a)
            G["c"], G["A"], G["B"] = a.T @ g + 2 * l2 * P["c"], x.T @ ga + 2 * l2 * P["A"], np.zeros_like(P["B"])
            gxx = gxx + ga @ P["A"].T
            L += l2 * float(np.sum(P["A"] ** 2) + np.sum(P["c"] ** 2))
        elif self.K:
            a, b = x @ P["A"], x @ P["B"]
            ga, gb = g[:, None] * P["c"] * b, g[:, None] * P["c"] * a
            G["c"] = (a * b).T @ g + 2 * l2 * P["c"]
            G["A"], G["B"] = x.T @ ga + 2 * l2 * P["A"], x.T @ gb + 2 * l2 * P["B"]
            gxx = gxx + ga @ P["A"].T + gb @ P["B"].T
            L += l2 * float(np.sum(P["A"] ** 2) + np.sum(P["B"] ** 2) + np.sum(P["c"] ** 2))
        if self.learn:
            gr = gxx * (np.abs(x0) < CLIP) / self.sd
            j = 0
            for q in GROUPS:
                M = len(INIT[q])
                G["th_" + q] = (gr[:, j:j + M] * d[q]).sum(0)
                if q == "va":
                    G["th_vb"] = (gr[:, j:j + M] * d["vb"]).sum(0)
                j += M
        return L, G, net


def sharpe(net, W=None):
    W = np.ones(len(net)) if W is None else W
    n = W.sum()
    m = (W * net).sum() / n
    return float(math.sqrt(HOURS_YEAR) * m / (math.sqrt((W * (net - m) ** 2).sum() / n) + 1e-12))


def fit(net, R, level, r, seed=0, steps=300, lr=0.03, lr_theta=0.02, l2=2e-2, block=60 * DAY, every=10):
    """One bagged member: weights from a bootstrap of blocks, the step with the best Sharpe ratio on the unseen blocks."""
    rng = np.random.default_rng(seed + 100)
    nb = max(len(r) // block, 3)
    cnt = np.bincount(rng.integers(0, nb, nb), minlength=nb)
    b = np.minimum(np.arange(len(r)) // block, nb - 1)
    W, V = cnt[b].astype(float), (cnt[b] == 0).astype(float)
    if V.sum() == 0:
        V = np.ones(len(r))
    opt = Adam(net.p, {k: (lr_theta if k.startswith("th_") else lr) for k in net.p})
    net.restandardise(R, level)
    best, state, hist = -9.0, None, []
    for it in range(steps + 1):
        _, G, x = net.loss_grad(R, level, r, W, l2)
        if it % every == 0:
            v = sharpe(x, V)
            hist.append(round(v, 3))
            if v > best and it > 0:
                best, state = v, ({k: q.copy() for k, q in net.p.items()}, net.mu.copy(), net.sd.copy(), it)
        opt.step(G)
        for k in net.p:
            if k.startswith("th_"):
                np.clip(net.p[k], net.lo, net.hi, out=net.p[k])
        if net.learn and it % 25 == 24:
            net.restandardise(R, level)
    net.p, net.mu, net.sd, at = state
    net.full = float(np.quantile(net.position(R, level), 0.95))
    return dict(oob_sharpe=round(best, 3), step=at, hist=hist, periods={k[3:]: np.exp(v).round(1).tolist() for k, v in net.p.items() if k.startswith("th_")})


def gradient_check(kind="product"):
    r = np.random.default_rng(0)
    P = grid()
    n = 900
    base = {c: (np.abs(r.normal(1, .3, (n, len(P)))).cumsum(1) * .05 + .2) for c in CHANNELS}
    for c in ("dist", "place", "ret"):
        base[c] = r.normal(0, .3, (n, len(P))).cumsum(1) * .2

    class R64(Rows):
        def __init__(self):
            self.g0, self.dg, self.K, self.n, self.A = float(np.log(P[0])), float(np.log(P[1] / P[0])), len(P), n, base

        def hat(self, theta):
            x = (np.asarray(theta, np.float64) - self.g0) / self.dg
            d = x[None, :] - np.arange(self.K)[:, None]
            on = np.abs(d) < 1.0
            return np.where(on, 1.0 - np.abs(d), 0.0), np.where(on, -np.where(d >= 0, 1.0, -1.0) / self.dg, 0.0)

    R, level = R64(), r.normal(0, 1, n)
    ret, W = r.normal(1e-4, 5e-3, n), r.integers(0, 3, n).astype(float)
    net = Policy(3, True, 1, np.float64, kind=kind)
    for k in net.p:
        net.p[k] = net.p[k] + r.normal(0, .05, net.p[k].shape)
    net.restandardise(R, level)
    _, G, _ = net.loss_grad(R, level, ret, W, 1e-3)
    worst = {}
    for k in net.p:
        for q in np.ndindex(net.p[k].shape):
            e, o = 1e-5, net.p[k][q]
            net.p[k][q] = o + e
            a = net.loss_grad(R, level, ret, W, 1e-3)[0]
            net.p[k][q] = o - e
            b = net.loss_grad(R, level, ret, W, 1e-3)[0]
            net.p[k][q] = o
            num = (a - b) / (2 * e)
            worst[k] = max(worst.get(k, 0.0), abs(num - G[k][q]) / (abs(num) + abs(G[k][q]) + 1e-6))
    return worst


if __name__ == "__main__":
    for kind in ("product", "tanh"):
        w = gradient_check(kind)
        print(kind, "largest relative gradient error:", "  ".join(f"{k} {v:.1e}" for k, v in w.items()), "OK" if max(w.values()) < 1e-3 else "MISMATCH")
