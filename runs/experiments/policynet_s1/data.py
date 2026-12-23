"""Hourly bars from the 15-minute cache of slow_money_s1, the filter bank of policy.py (cached), and the way back: an hourly
position on the 15-minute engine, so every number is made by the same code as the manual search's. python data.py"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "slow_money_s1"))
sys.path.insert(0, str(HERE.parent / "seriesnet_s1"))
from engine import bars  # noqa: E402

CACHE = Path("D:/Разобрать/nt/nt_hyp_data/policy")
CH = ("dist", "v", "up", "dn", "place", "ret")


def hourly(name):
    B = bars(name)
    h = B["b"] // 4
    g = pd.DataFrame({k: B[k] for k in ("open", "high", "low", "close", "rv")}).groupby(h)
    x = pd.DataFrame(dict(open=g["open"].first(), high=g["high"].max(), low=g["low"].min(), close=g["close"].last(), rv=g["rv"].sum()))
    H = {k: x[k].to_numpy(float) for k in x}
    H["h"] = x.index.to_numpy()
    H["year"] = pd.to_datetime(H["h"] * 3600, unit="s").year.to_numpy()
    o = H["open"]
    H["r"] = np.zeros(len(o))
    H["r"][:-2] = o[2:] / o[1:-1] - 1.0                      # decided at the hour's close, open[t+1] -> open[t+2]
    return H, B


def build(name):
    import policy
    H, _ = hourly(name)
    d = CACHE / name
    d.mkdir(parents=True, exist_ok=True)
    P = policy.grid()
    out, level = policy.bank(H, P)
    for c, a in out.items():
        assert np.isfinite(a).all(), c
        np.save(d / f"{c}.npy", a)
    np.save(d / "level.npy", level)
    return H


def load(name, hi=None):
    """({channel: rows}, level) of the first ``hi`` hours."""
    d = CACHE / name
    return {c: np.load(d / f"{c}.npy", mmap_mode="r")[:hi] for c in CH}, np.load(d / "level.npy")[:hi]


def to_bars(H, B, p):
    """The hourly position on 15-minute bars: a decision at an hour's close is the position from that bar on."""
    last = np.searchsorted(H["h"], (B["b"] + 1) // 4 - 1, side="right") - 1        # the newest closed hour at each bar's close
    return np.where(last >= 0, p[np.maximum(last, 0)], 0.0)


if __name__ == "__main__":
    for n in ("bitstamp",):                                          # never the Binance file: it holds blocks that no study may score
        t0 = time.time()
        H = build(n)
        t = pd.to_datetime(H["h"][[0, -1]] * 3600, unit="s")
        print(n, len(H["h"]), t[0], t[1], "hours without a gap:", bool((np.diff(H["h"]) == 1).all()), f"{time.time() - t0:.0f} s")
        _, B = hourly(n)
        p = np.random.default_rng(0).random(len(H["h"]))
        from engine import pnl
        a, b = pnl(p, H["r"], 0.0)[5:-5].sum(), pnl(to_bars(H, B, p), B["r"], 0.0)[20:-20].sum()
        print("  sum of gross returns, hourly and on 15-minute bars:", round(a, 4), round(b, 4))
