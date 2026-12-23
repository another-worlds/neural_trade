"""The project's three classic rules (strategy/ta_rules.py) in a form that costs about a millisecond per block: the positions of ``run_backtest`` from sorted events. run.py check compares it with the engine."""
import numpy as np
from scipy.signal import lfilter

HOLD = 1440
SPACE = {"ta_ma_cross": (("fast", 2, 30, int), ("slow", 30, 240, int)), "ta_rsi": (("period", 2, 60, int), ("lower", 10.0, 40.0, float), ("upper", 60.0, 90.0, float)),
         "ta_bollinger": (("period", 5, 120, int), ("k", 1.0, 3.0, float))}


def sma(c, n):
    s, out = np.cumsum(np.r_[0.0, c - c[0]]), np.full(len(c), np.nan)
    out[n - 1:] = (s[n:] - s[:-n]) / n + c[0]
    return out


def rsi(c, n):
    out, d = np.full(len(c), np.nan), np.diff(c)
    a, r = (n - 1) / n, []
    for x in (np.maximum(d, 0.0), np.maximum(-d, 0.0)):
        y0 = x[:n].mean()
        r.append(np.r_[y0, lfilter([1 / n], [1.0, -a], x[n:], zi=[a * y0])[0]])
    g, l = r  # noqa: E741
    with np.errstate(divide="ignore", invalid="ignore"):
        v = 100.0 - 100.0 / (1.0 + g / l)
    out[n:] = np.where(l == 0, np.where(g == 0, 50.0, 100.0), v)
    return out


def signals(rule, p, c):
    """(entry side at every close when flat, leave a long, leave a short, bars to wait)."""
    if rule == "ta_ma_cross":
        d = np.zeros(len(c)) if p["fast"] == p["slow"] else sma(c, p["fast"]) - sma(c, p["slow"])
        d = np.where(np.isfinite(d), d, 0.0)
        return np.sign(d).astype(np.int8), d < 0, d > 0, p["slow"]
    if rule == "ta_rsi":
        r = rsi(c, p["period"])
        with np.errstate(invalid="ignore"):
            return (r < p["lower"]).astype(np.int8) - (r > p["upper"]).astype(np.int8), r >= 50.0, r <= 50.0, p["period"]
    m, q = sma(c, p["period"]), sma((c - c.mean()) ** 2, p["period"])
    sd = np.sqrt(np.maximum(q - (m - c.mean()) ** 2, 0.0))
    with np.errstate(invalid="ignore"):
        return (c > m + p["k"] * sd).astype(np.int8) - (c < m - p["k"] * sd).astype(np.int8), c < m, c > m, p["period"]


def _next(flag):
    """For every bar the first bar at or after it where ``flag`` holds (len(flag) if none)."""
    n = len(flag)
    i = np.where(flag, np.arange(n), n)
    return np.minimum.accumulate(i[::-1])[::-1].tolist()


def trades(rule, p, c, hold=HOLD):
    """Entry bar, exit bar (at whose open the trade ends; len(c) = closed at the last close) and side of every trade, as run_backtest makes them."""
    want, ol, os_, wait = signals(rule, p, c)
    n, E = len(c), []
    w, nl, ns, side = _next((want != 0) & (np.arange(n) >= wait) & (np.arange(n) < n - 1)), _next(ol), _next(os_), want.tolist()
    t = 0
    while t < n:
        d = w[t]
        if d >= n:
            break
        s, e = side[d], d + 1                                    # decided at the close of d, filled at the open of e
        u = min((nl if s > 0 else ns)[e], e + hold - 1)            # the close at which the exit is asked for
        x = u + 1                                                  # filled at the next open; the close of that bar may decide again
        E.append((e, min(x, n), s))
        t = x
    return E


def own_returns(E, o, c):
    """The return of the book in every minute at cost 0, exactly as the engine marks it: the size of a trade is fixed at its entry, one trade at a time, at least one minute flat between two."""
    n = len(c)
    f, g = np.r_[o[0], c[:-1]], c.copy()                            # the prices at which the minute starts and ends for the book
    s, at = np.zeros(n + 2), np.zeros(n + 2)
    if not E:
        return np.zeros(n)
    e, x, d = np.array(E).T
    np.add.at(s, e, d)
    np.add.at(s, x + 1, -d)                                          # the bar at whose open the trade ends still carries the move from the last close
    np.add.at(at, e, o[e])
    np.add.at(at, x + 1, -o[e])
    f[e] = o[e]
    g[x[x < n]] = o[x[x < n]]
    s, at = np.cumsum(s)[:n], np.cumsum(at)[:n]
    return np.where(s != 0, s * (g - f) / np.where(s != 0, at + s * (f - at), 1.0), 0.0)


def draw(rule, g):
    return {k: int(g.integers(lo, hi + 1)) if t is int else float(g.uniform(lo, hi)) for k, lo, hi, t in SPACE[rule]}
