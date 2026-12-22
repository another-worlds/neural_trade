"""ind_skip_s2: 19 indicators of a 60-bar window, in units free of price level and volatility (numpy, for whole series).

The same families and textbook ladder as seriesnet_s1's arm L60, but read inside the model's own 60-bar window: every moving
average has 60 (or 59) weights that sum to one. ``plugin/ind_skip.py`` computes the same numbers inside the network.
  4 RSI, 4 distance to an EMA over sigma sqrt(P), 3 Bollinger positions, 3 money flows, 3 stochastics, 2 ratios of volatility
"""
import math

import numpy as np
import pandas as pd

L, EPS = 60, 1e-12


def ladder(p_max, k, p_min=4.0):
    return np.exp(np.linspace(math.log(p_min), math.log(p_max), k)).round(2).tolist()


P = dict(rsi=ladder(60, 4), dist=ladder(60, 4), boll=ladder(60, 3, 8.0), flow=ladder(60, 3, 8.0), stoch=ladder(60, 3, 8.0), va=[4.0, 15.0], vb=[30.0, 60.0])


def weights(p, n):
    """EMA weights of the last ``n`` bars, newest first, normalised to one."""
    w = (1.0 - 2.0 / (p + 1.0)) ** np.arange(n)
    return w / w.sum()


def names():
    out = [f"{k} {p:.0f}" for k in ("rsi", "dist", "boll", "flow", "stoch") for p in P[k]]
    return out + [f"vol {a:.0f}/{b:.0f}" for a, b in zip(P["va"], P["vb"])]


def indicators(o, h, lo, c, v):
    """[n, 19]; rows before bar 59 are NaN."""
    d = np.diff(c, prepend=c[0])
    fir = lambda x, w: np.convolve(x, w)[:len(x)]  # noqa: E731
    cols = []
    for p in P["rsi"]:
        w = weights(p, L - 1)
        u, n = fir(np.maximum(d, 0), w), fir(np.maximum(-d, 0), w)
        cols.append((u - n) / (u + n + EPS))
    for p in P["dist"]:
        cols.append((c - fir(c, weights(p, L))) / np.sqrt(fir(d * d, weights(p, L - 1)) * p + EPS))
    for p in P["boll"]:
        w = weights(p, L)
        m = fir(c, w)
        ref = c.mean()
        s = np.sqrt(np.maximum(fir((c - ref) ** 2, w) - (m - ref) ** 2, 0.0))
        cols.append((c - m) / (s + 1e-7))
    for p in P["flow"]:
        w = weights(p, L - 1)
        cols.append(fir(np.sign(d) * v, w) / (fir(v, w) + 1e-6))
    for p in P["stoch"]:
        k = max(int(round(p)), 2)
        hh, ll = pd.Series(h).rolling(k).max().to_numpy(), pd.Series(lo).rolling(k).min().to_numpy()
        cols.append((c - ll) / np.where(hh > ll, hh - ll, 1.0) - 0.5)
    for a, b in zip(P["va"], P["vb"]):
        cols.append(np.log(fir(d * d, weights(a, L - 1)) + EPS) - np.log(fir(d * d, weights(b, L - 1)) + EPS))
    x = np.column_stack(cols)
    x[:L - 1] = np.nan
    return x


LAGS = (1, 5, 10, 15, 20, 30)


def trailing(c, scale_free=False):
    """The network's present skip features: close changes over the lags and the window, and the log of the one-bar volatility."""
    d = np.diff(c, prepend=c[0])
    s = pd.Series(d).rolling(L - 1).std(ddof=0).to_numpy()
    cols = [c - np.concatenate([np.full(k, np.nan), c[:-k]]) for k in (*LAGS, L - 1)]
    if scale_free:
        cols = [x / (s * math.sqrt(k) + EPS) for x, k in zip(cols, (*LAGS, L - 1))]
    return np.column_stack(cols + [np.log(s + 1e-6)])
