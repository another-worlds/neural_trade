"""seriesnet_s1: the filter bank. Every indicator family is computed once, causally, on the whole series, at K periods on a
log grid; a network then reads an indicator of ANY period by interpolating between two grid periods, so the period is
learnable by gradient, costs nothing per step, and is not cut at a 60-bar window.

Channels at bar t, from bars up to t only (EMA of period P: alpha = 2 / (P + 1), started at the first bar):
  up, dn     EMA of max(r, 0) and max(-r, 0), r the log return           -> RSI = (up - dn) / (up + dn)
  dist       log close - EMA(log close)                                  -> trend; the MACD is a difference of two
  std        the EMA standard deviation of the log close                 -> Bollinger position = dist / std
  rv         EMA of r^2                                                  -> volatility, HAR-like
  pk         EMA of ln(high/low)^2 / (4 ln 2), Parkinson's variance      -> the same from the range
  vol, svol  EMA of volume and of sign(r) * volume                       -> money flow = svol / vol
  stoch      (close - lowest low) / (highest high - lowest low) over P bars, minus 0.5
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

CHANNELS = ("up", "dn", "dist", "std", "rv", "pk", "vol", "svol", "stoch")


def grid(p_min=2.0, p_max=2880.0, k=26):
    return np.exp(np.linspace(np.log(p_min), np.log(p_max), k))


def ema(x, p):
    a = 2.0 / (p + 1.0)
    y, _ = lfilter([a], [1.0, -(1.0 - a)], x, zi=[(1.0 - a) * x[0]])
    return y


def build(df, periods, channels=CHANNELS, dtype=np.float32):
    """{channel: [n, K]} float32 for the OHLCV frame ``df`` (columns open, high, low, close, volume)."""
    o, h, lo, c, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    lc = np.log(c)
    r = np.diff(lc, prepend=lc[0])
    r2, rng = r * r, np.log(np.maximum(h, 1e-12) / np.maximum(lo, 1e-12)) ** 2 / (4 * np.log(2.0))
    ref = lc - lc[0]
    n, out = len(c), {}
    for ch in channels:
        A = np.empty((n, len(periods)), dtype=dtype)
        for j, p in enumerate(periods):
            if ch == "up":
                y = ema(np.maximum(r, 0), p)
            elif ch == "dn":
                y = ema(np.maximum(-r, 0), p)
            elif ch == "dist":
                y = ref - ema(ref, p)
            elif ch == "std":
                m = ema(ref, p)
                a = 2.0 / (p + 1.0)
                # the exact recursion of the exponentially weighted variance: V = (1 - a) (V + a (x - m_prev)^2)
                d = ref - np.concatenate([[ref[0]], m[:-1]])
                y = np.sqrt(np.maximum(lfilter([(1 - a) * a], [1.0, -(1.0 - a)], d * d), 0.0))
            elif ch == "rv":
                y = ema(r2, p)
            elif ch == "pk":
                y = ema(rng, p)
            elif ch == "vol":
                y = ema(v, p)
            elif ch == "svol":
                y = ema(np.sign(r) * v, p)
            elif ch == "stoch":
                w = max(int(round(p)), 2)
                hh = pd.Series(h).rolling(w, min_periods=1).max().to_numpy()
                ll = pd.Series(lo).rolling(w, min_periods=1).min().to_numpy()
                y = np.where(hh > ll, (c - ll) / np.where(hh > ll, hh - ll, 1.0), 0.5) - 0.5
            else:
                raise ValueError(ch)
            A[:, j] = y
        out[ch] = A
    return out


def interp(A, p, periods):
    """The channel ``A`` [n, K] read at period p (numpy twin of the network's read-out)."""
    g = np.log(periods)
    x = (np.log(p) - g[0]) / (g[1] - g[0])
    j = int(np.clip(np.floor(x), 0, len(g) - 2))
    w = x - j
    return (1 - w) * A[:, j] + w * A[:, j + 1]


if __name__ == "__main__":
    # self-check: causality, and the error of reading a period between two grid nodes
    import sys
    df = pd.read_csv(sys.argv[1], nrows=60000)
    P = grid()
    print("grid:", np.round(P, 1))
    B = build(df, P)
    cut = 45000
    B2 = build(df.iloc[:cut], P)
    print("causal (last row equal when the future is cut):", {k: bool(np.allclose(B[k][cut - 1], B2[k][-1], rtol=1e-6, atol=1e-9)) for k in B})
    lc = np.log(df.close.to_numpy(float))
    r = np.diff(lc, prepend=lc[0])
    ref = lc - lc[0]
    for p in (14.0, 45.0, 100.0, 700.0):
        u, d = ema(np.maximum(r, 0), p), ema(np.maximum(-r, 0), p)
        exact = (u - d) / (u + d + 1e-15)
        ui, di = interp(B["up"], p, P), interp(B["dn"], p, P)
        got = (ui - di) / (ui + di + 1e-15)
        s = slice(5000, None)
        dd = ref - ema(ref, p)
        print(f"P={p:5.0f}: RSI corr {np.corrcoef(exact[s], got[s])[0, 1]:.5f}, rms error / rms {np.sqrt(np.mean((exact[s] - got[s]) ** 2)) / exact[s].std():.4f}"
              f" | distance corr {np.corrcoef(dd[s], interp(B['dist'], p, P)[s])[0, 1]:.5f}"
              f" | rv corr {np.corrcoef(ema(r * r, p)[s], interp(B['rv'], p, P)[s])[0, 1]:.5f}")
    print({k: (round(float(v[5000:].mean()), 6), round(float(v[5000:].std()), 6)) for k, v in B.items()}, "NaN:", sum(int(np.isnan(v).sum()) for v in B.values()))
