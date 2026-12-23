"""The project's two comparisons with random trades in a form that costs milliseconds: positions at the close of every bar, one matrix product per market."""
import numpy as np

DRAWS = {}


def rank(own, rnd):
    """p = (1 + random runs at least as good) / (1 + runs), as the project's percentile counts them."""
    return float((1 + np.sum(rnd >= own)) / (1 + len(rnd)))


def entries(n, rate, hold, size, seeds):
    """RandomSignal with seeds 0..seeds-1: the same draws and the same rules as ``run_backtest`` applies to it. Positions [seeds, n] at the closes, and the fills as shares of the equity."""
    if (n, seeds) not in DRAWS:
        g = [np.random.default_rng(k) for k in range(seeds)]
        DRAWS[n, seeds] = [(q.uniform(size=n)[: n - 1], q.integers(0, 2, size=n)) for q in g]
    row, at, sign = [], [], []
    for k, (u, side) in enumerate(DRAWS[n, seeds]):
        t, e = -1, []
        for i in np.flatnonzero(u < rate).tolist():
            if i > t:                                                         # flat at the close of bar i: in at the open of i + 1, out at the open of i + 1 + hold
                e.append(i)
                t = i + hold
        row.append(np.full(len(e), k))
        at.append(np.array(e, dtype=int) + 1)
        sign.append(np.where(side[at[-1] - 1], size, -size))
    row, at, sign = np.concatenate(row), np.concatenate(at), np.concatenate(sign)
    D, F = np.zeros((seeds, n + 1), np.float32), np.zeros((seeds, n + 1), np.float32)
    out = np.minimum(at + hold, n)
    D[row, at], F[row, at] = sign, size
    np.add.at(D, (row, out), -sign)
    np.add.at(F, (row, np.minimum(out, n - 1)), size)                         # what is still open is closed at the last bar
    return np.cumsum(D, 1)[:, :n], F[:, :n]


def shifted(events, shifts):
    """The exposure strategy's fills moved round the block: flat until the first one. Positions and fills as above."""
    n = len(events)
    P, F = np.zeros((len(shifts), n), np.float32), np.zeros((len(shifts), n), np.float32)
    at = np.flatnonzero(np.isfinite(events))
    for k, s in enumerate(shifts):
        e = np.sort((at + int(s)) % n)
        e = e[e > 0]
        v = events[(e - int(s)) % n]
        P[k] = np.repeat(np.r_[0.0, v], np.diff(np.r_[0, e, n]))
        F[k, e] = np.abs(np.diff(np.r_[0.0, v]))
        F[k, n - 1] += abs(v[-1]) if len(v) else 0.0
    return P, F


def scores(P, F, r, cost, per_year):
    """Total return and Sharpe ratio of every row of positions on the bar returns ``r``; the log of 1 + return by its series up to the third power."""
    r, n = r.astype(np.float32), P.shape[1]
    s1, s2 = (P @ r).astype(np.float64), ((P * P) @ (r * r)).astype(np.float64)
    if cost:
        s2 += cost ** 2 * (F * F).sum(1) - 2 * cost * ((P * F) @ r)
        s1 -= cost * F.sum(1)
    s3 = ((P * P * P) @ (r * r * r)).astype(np.float64)
    sd = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0))
    return np.expm1(s1 - s2 / 2 + s3 / 3), s1 / n / (sd + 1e-18) * per_year ** .5
