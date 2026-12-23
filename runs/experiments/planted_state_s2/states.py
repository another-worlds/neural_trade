"""planted_state_s2, run before the SPEC (7 minutes, prints): how much of a rule "RSI 15, read by the state of the market" do two formulas see on the network's thirty days, for five kinds of state?
Trial draws only (seed 100), no network. The market of the study (S20: moves of 10 against 50 minutes) had been made before this ran and was kept."""
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import market as K
import run as Q

V = Q.module(Q.EXP / "even_s1/run.py", "even_run")
V.R.ME.setup()
DF = pd.read_csv(K.SOURCE)
C0 = np.log(DF["close"].to_numpy(float))
PREV = np.concatenate([[np.log(DF["open"].iloc[0])], C0[:-1]])
OPEN, HIGH, LOW, CC = (np.log(DF[k].to_numpy(float)) - PREV for k in ("open", "high", "low", "close"))
ABSR, VOL = np.abs(CC), DF["volume"].to_numpy(float)
U = np.random.default_rng(100).random(len(CC))


def ratio(x, a, b):
    short, long = (pd.Series(x).rolling(n, min_periods=1).mean().to_numpy() + 1e-9 for n in (a, b))
    z = np.log(short / long)
    return np.tanh((z - z[1000:].mean()) / z[1000:].std())


def draw_trend(kappa, c, slow, spread):
    """The state is how one-sided the last ``slow`` minutes were: |RSI - 50|."""
    a1, a2, k = 2 / 16, 2 / (slow + 1), 1 / .33
    b1, b2 = 1 - a1, 1 - a2
    g1 = l1 = g2 = l2 = float(np.mean(ABSR[:1000])) / 2
    n, w, tanh = len(ABSR), 0.0, math.tanh
    s, W, G = np.empty(n), np.empty(n), np.empty(n)
    ar, ul = ABSR.tolist(), U.tolist()
    for t in range(n):
        x = ar[t]
        if ul[t] < .5 + kappa * w:
            g1, l1, g2, l2, s[t] = b1 * g1 + a1 * x, b1 * l1, b2 * g2 + a2 * x, b2 * l2, 1.0
        else:
            g1, l1, g2, l2, s[t] = b1 * g1, b1 * l1 + a1 * x, b2 * g2, b2 * l2 + a2 * x, -1.0
        q, r = (g1 - l1) / (g1 + l1), abs(g2 - l2) / (g2 + l2)
        w = tanh(k * q) * (tanh(r / spread) - c)
        W[t], G[t] = w, q
    return s, W, G


def fixed(draw, steps=5):
    c = 0.0
    for _ in range(steps):
        _, W, G = draw(c)
        c += float((G * W).sum() / (G * np.tanh(G / .33)).sum())
    return c


def evaluate(name, s, w):
    flip = s != np.where(CC < 0, -1.0, 1.0)
    o, h, lo, c = np.where(flip, -OPEN, OPEN), np.where(flip, -LOW, HIGH), np.where(flip, -HIGH, LOW), np.where(flip, -CC, CC)
    close = np.cumsum(c) + PREV[0]
    before = np.concatenate([[PREV[0]], close[:-1]])
    M = V.R.market(dict(x_open=np.exp(before + o), x_high=np.exp(before + h), x_low=np.exp(before + lo), x_close=np.exp(close), x_volume=VOL), "x", DF["timestamp"][0])
    c, a, b, pool, R = M["c"], M["A"], M["B"], ThreadPoolExecutor(6), []
    for f in Q.CELLS:
        tr, va, te = (Q.rows(Q.old_cell(f), n) for n in ("train", "val", "test"))
        y = c[tr + 16] / c[tr + 1] - 1
        g = np.abs(y) > 5e-4
        fit, sign = tr[g], np.sign(y[g])
        F = V.Odd(a[tr], b[tr])
        X, q = F(a[fit], b[fit]), [float(V.L.aucs(pool, c, te, w[te][:, None])[0][0])]
        for k in (29, 435):
            W = np.column_stack([V.solve(X[:, :k].T @ X[:, :k], X[:, :k].T @ sign, len(sign), e) for e in Q.PEN])
            j = int(np.argmax(V.L.aucs(pool, c, va, F(a[va], b[va])[:, :k] @ W)[0]))
            q.append(float(V.L.aucs(pool, c, te, (F(a[te], b[te])[:, :k] @ W[:, j])[:, None])[0][0]))
        R.append(q)
    m = np.mean(R, 0)
    print(f"{name}: planted score {m[0]:.4f} | signed inputs {m[1]:.4f} (R {(m[1] - .5) / (m[0] - .5):.2f}) | with the state {m[2]:.4f} (R {(m[2] - .5) / (m[0] - .5):.2f})", flush=True)


if __name__ == "__main__":
    for name, z in (("moves 10/50", ratio(ABSR, 10, 50)), ("volume 10/50", ratio(VOL, 10, 50)), ("volume 50/1440", ratio(VOL, 50, 1440))):
        c = fixed(lambda c: K.draw(ABSR, z, .33, U, c))  # noqa: B023
        evaluate(f"{name}, kappa .33", *K.draw(ABSR, z, .33, U, c)[:2])
    for slow, spread in ((45, .20), (60, .18)):
        for kappa in (.33, .45):
            c = fixed(lambda c: draw_trend(kappa, c, slow, spread))  # noqa: B023
            evaluate(f"one-sidedness of {slow} minutes, kappa {kappa}", *draw_trend(kappa, c, slow, spread)[:2])
