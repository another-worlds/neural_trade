"""slow_money_s1: 15-minute bars and a long/flat backtest with real costs.

Bars: from the minute files, UTC (Bitstamp cut at 2025-07-20; Binance 2025-10-01..2026-10-01). A decision is taken at the close
of bar t and filled at the open of bar t+1; the position earns open-to-open returns. Cost: 10 bps of the traded value per side
unless stated. Positions are fractions of the capital in [0, 1] (spot, no leverage, no shorts).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "deep_history_s1"))
CACHE = Path("D:/Разобрать/nt/nt_hyp_data/bars15")
BAR = 15
PER_YEAR = 365.25 * 24 * 60 / BAR
CLOSED = [("2025-12-17", "2025-12-29"), ("2026-06-21", "2026-07-02"), ("2026-07-22", "2026-08-02"), ("2026-08-22", "2026-09-02"),
          ("2026-09-22", "2026-10-13")]             # the never-scored Binance blocks: no profit is read there


def bars(name):
    f = CACHE / f"{name}.npz"
    if not f.exists():
        import prep
        d, miss = prep.load(name)
        b = d["m"].to_numpy() // BAR
        g = d.assign(r2=np.log(d["close"]).diff().fillna(0.0) ** 2, miss=miss.astype(float)).groupby(b)
        x = pd.DataFrame(dict(open=g["open"].first(), high=g["high"].max(), low=g["low"].min(), close=g["close"].last(),
                              volume=g["volume"].sum(), rv=g["r2"].sum(), miss=g["miss"].mean()))
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, b=x.index.to_numpy(), **{k: x[k].to_numpy(float) for k in x})
    with np.load(f) as z:
        M = {k: z[k] for k in z.files}
    M["t"] = pd.to_datetime(M["b"] * BAR * 60, unit="s")
    M["year"] = M["t"].year.to_numpy()
    o = M["open"]
    M["r"] = np.zeros(len(o))                         # what a position decided at t earns: open[t+1] -> open[t+2]
    M["r"][:-2] = o[2:] / o[1:-1] - 1.0
    M["seen"] = np.ones(len(o), bool)
    if name == "binance":
        for a, b in CLOSED:
            M["seen"] &= ~((M["t"] >= a) & (M["t"] < b)).to_numpy() if hasattr((M["t"] >= a), "to_numpy") else ~((M["t"] >= a) & (M["t"] < b))
        M["seen"] &= np.asarray(M["t"] < "2026-10-01")
    return M


def pnl(p, r, cost=10e-4):
    """Net return of every bar for positions ``p`` decided at its start (the trade p[t-1] -> p[t] is paid in bar t)."""
    return p * r - cost * np.abs(np.diff(p, prepend=0.0))


def account(p, o, cost=10e-4):
    """The same net returns for an account that really holds coins: it trades at the open of t+1 only when the target ``p[t]`` changes,
    and pays for the difference to its drifted weight. ``pnl`` puts the position back to its fraction at every bar for free."""
    n, x, w = len(o), np.zeros(len(o)), 0.0
    i = np.flatnonzero(np.diff(p, prepend=0.0) != 0)
    i = i[i < n - 2]
    for a, b in zip(i, np.append(i[1:], n - 2)):
        q, fee = float(p[a]), cost * abs(float(p[a]) - w)
        w = 0.0
        if q > 0:
            v = 1.0 + q * (o[a + 2:b + 2] / o[a + 1] - 1.0)           # the account after the bars a .. b-1, 1 at the trade
            x[a:b] = v / np.concatenate([[1.0], v[:-1]]) - 1.0
            w = q * o[b + 1] / o[a + 1] / v[-1]
        x[a] = (1.0 + x[a]) * (1.0 - fee) - 1.0
    return x


def stats(x, p=None):
    """Annual figures of the bar returns ``x``."""
    eq = np.cumprod(1.0 + x)
    dd = 1.0 - eq / np.maximum.accumulate(np.maximum(eq, 1.0))
    yrs = len(x) / PER_YEAR
    # the Sharpe ratio from daily sums: neighbouring 15-minute bars are not independent of the position's clock
    d = np.add.reduceat(x, np.arange(0, len(x), 96))
    out = dict(cagr=float(eq[-1] ** (1 / yrs) - 1), sharpe=float(d.mean() / (d.std() + 1e-12) * math.sqrt(365.25)), max_dd=float(dd.max()),
               vol=float(d.std() * math.sqrt(365.25)), total=float(eq[-1] - 1))
    out["calmar"] = out["cagr"] / max(out["max_dd"], 1e-9)
    if p is not None:
        out.update(turnover=float(np.abs(np.diff(p, prepend=0.0)).sum() / yrs), exposure=float(np.mean(p)))
    return out


def ema(x, p):
    from scipy.signal import lfilter
    a = 2.0 / (p + 1.0)
    return lfilter([a], [1.0, -(1.0 - a)], x, zi=[(1.0 - a) * x[0]])[0]


if __name__ == "__main__":
    for n in ("bitstamp", "binance"):
        M = bars(n)
        print(n, len(M["b"]), M["t"][0], M["t"][-1], "bars with missing minutes", int((M["miss"] > 0).sum()), "seen", int(M["seen"].sum()))
        w = M["seen"] & (M["year"] >= 2019)
        print("  buy and hold", {k: round(v, 3) for k, v in stats(M["r"][w]).items()})
