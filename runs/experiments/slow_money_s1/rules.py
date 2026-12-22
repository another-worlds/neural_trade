"""slow_money_s1: the manual search. Classic long/flat rules on 15-minute bars, periods in days, 10 bps per side, and a yearly
walk-forward: in every year the rule (or the five best rules) with the highest net Sharpe on all earlier data trades.

Families (periods in days): ma (fast, slow), ts-momentum (look-back), donchian (entry N, exit N/2), bollinger breakout (N, k),
rsi trend (N, level), each alone and with a volatility target (size = target / 20-day volatility, at most 1, moved only when it
is off by a fifth). Run: python rules.py -> out/rules.json, out/rules_pos.npz
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from engine import HERE, PER_YEAR, bars, ema, pnl, stats

D = 96                                                       # bars per day


def hold(enter, leave):
    """1 from an entry signal to the next exit signal."""
    s = np.where(enter, 1.0, np.where(leave, 0.0, np.nan))
    s[0] = 0.0 if np.isnan(s[0]) else s[0]
    return pd.Series(s).ffill().to_numpy()


def signals(M):
    lc = np.log(M["close"])
    hi, lo, c = pd.Series(M["high"]), pd.Series(M["low"]), M["close"]
    r = np.diff(lc, prepend=lc[0])
    out = {}
    E = {d: ema(lc, d * D) for d in (.5, 1, 2, 5, 10, 20, 50, 100, 200)}
    for f in (.5, 1, 2, 5, 10, 20, 50):
        for s in (5, 10, 20, 50, 100, 200):
            if s >= 3 * f:
                out[f"ma {f}/{s}"] = (E[f] > E[s]).astype(float)
    for d in (3, 7, 14, 28, 56, 90, 180):
        k = d * D
        m = np.zeros(len(lc))
        m[k:] = lc[k:] - lc[:-k]
        out[f"mom {d}"] = (m > 0).astype(float)
    for d in (3, 7, 14, 28, 55, 100):
        k = d * D
        hh, ll = hi.rolling(k, min_periods=k).max().shift(1).to_numpy(), lo.rolling(k // 2, min_periods=k // 2).min().shift(1).to_numpy()
        out[f"donchian {d}"] = hold(c > hh, c < ll)
    for d in (3, 7, 14, 28, 55):
        k = d * D
        x = pd.Series(lc)
        m, s = x.rolling(k).mean().to_numpy(), x.rolling(k).std().to_numpy()
        for z in (1.0, 2.0):
            out[f"boll {d}/{z:.0f}"] = hold(lc > m + z * s, lc < m)
    for d in (2, 5, 14, 28):
        u, v = ema(np.maximum(r, 0), d * D), ema(np.maximum(-r, 0), d * D)
        x = 100 * u / (u + v + 1e-12)
        for lev in (50, 52, 55):
            out[f"rsi {d}/{lev}"] = hold(x > lev, x < 100 - lev)
    warm = 200 * D
    for k in out:
        out[k][:warm] = 0.0
    return out


def vol_scale(M, target, days=20, band=0.2):
    v = np.sqrt(ema(M["rv"], days * D) * PER_YEAR)
    w = np.minimum(target / np.maximum(v, 1e-6), 1.0)
    out, cur = np.empty(len(w)), w[0]
    for i in range(len(w)):
        if abs(w[i] - cur) > band * cur or (w[i] == 1.0 and cur < 1.0 and i % D == 0):
            cur = w[i]
        out[i] = cur
    return out


def all_rules(M):
    S = signals(M)
    R = dict(S)
    for tg in (0.4, 0.6):
        w = vol_scale(M, tg)
        R.update({f"{k} @{tg}": s * w for k, s in S.items()})
        R[f"hold @{tg}"] = np.where(np.arange(len(w)) < 200 * D, 0.0, w)
    return R


def walk(R, M, years, top=1, crit="sharpe"):
    """Positions of the walk-forward: each year the best ``top`` rules of all earlier data, equal weights."""
    pos, picks = np.zeros(len(M["r"])), {}
    P = {k: pnl(p, M["r"]) for k, p in R.items()}
    start = 200 * D
    for y in years:
        past = (M["year"] < y)
        past[:start] = False
        sc = {k: stats(x[past])[crit] for k, x in P.items()}
        best = sorted(sc, key=sc.get, reverse=True)[:top]
        picks[int(y)] = best
        w = M["year"] == y
        pos[w] = np.mean([R[k][w] for k in best], axis=0)
    return pos, picks


if __name__ == "__main__":
    t0 = time.time()
    B, N = bars("bitstamp"), bars("binance")
    R = all_rules(B)
    years = range(2019, 2026)
    w = B["year"] >= 2019
    out = dict(n_rules=len(R), walk={}, picks={}, by_year={})
    f = lambda s: "  ".join(f"{k} {v:+.2f}" for k, v in s.items() if k != "total")  # noqa: E731
    rows = {"buy and hold": np.where(w, 1.0, 0.0)}
    for tg in (0.4, 0.6):
        rows[f"hold @{tg}"] = np.where(w, R[f"hold @{tg}"], 0.0)
    for top in (1, 5, 20):
        rows[f"manual search, best {top}"], out["picks"][top] = walk(R, B, years, top)
    rows["all rules, equal"] = np.where(w, np.mean([R[k] for k in R], axis=0), 0.0)
    print(f"{len(R)} rules, walk-forward 2019-01..2025-07-20, 10 bps per side")
    for k, p in rows.items():
        x = pnl(p, B["r"])
        out["walk"][k] = stats(x[w], p[w])
        out["by_year"][k] = {int(y): round(stats(x[B["year"] == y])["total"], 3) for y in years}
        print(f"  {k:26s} {f(out['walk'][k])}")
        print(f"  {'':26s} by year {out['by_year'][k]}")
    print("picks:", out["picks"][1])
    ins = {k: stats(pnl(p, B["r"])[w])["sharpe"] for k, p in R.items()}
    top = sorted(ins, key=ins.get, reverse=True)
    print("in-sample 2019-2025 Sharpe: best", [(k, round(ins[k], 2)) for k in top[:6]], "median", round(float(np.median(list(ins.values()))), 2))
    RN = all_rules(N) if len(N["r"]) > 200 * D else {}
    np.savez_compressed(HERE / "out_rules_pos.npz", **{k.replace("/", "_"): p.astype(np.float32) for k, p in rows.items()})
    json.dump(out, open(HERE / "rules.json", "w"), indent=1)
    print(f"{time.time() - t0:.0f} s")
