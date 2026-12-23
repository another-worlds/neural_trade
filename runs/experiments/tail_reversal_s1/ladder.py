"""tail_reversal_s1, follow-up (exploratory, the same history): no rule is chosen. The position grows with the depth of the drop.

Severity of minute t: the share of the five trailing quantiles (99, 99.5, 99.8, 99.9, 99.95% of |return| over the look-back, last
180 days) that the drop over L minutes passes, averaged over the look-backs of the variant. Target position: the largest
severity of the last H minutes (it is raised while the crash deepens and held H minutes after the last signal). Decided at
the close, filled at the next open, 10 bps of the traded value per side, long only. python ladder.py -> out/ladder.json
"""
import json
import math
import sys

import numpy as np
from scipy.ndimage import maximum_filter1d

from run import HERE, market, thresholds

sys.path.insert(0, str(HERE.parent / "slow_money_s1"))
from engine import account  # noqa: E402

VARIANTS = {"4 h": ((240,), 240), "2 + 4 h": ((120, 240), 240), "1 + 2 + 4 h": ((60, 120, 240), 240), "4 h, held 1 h": ((240,), 60)}


def ladder(M, TH, Ls, H):
    s = np.zeros(len(M["o"]))
    for L in Ls:
        r, a, T = TH[L]
        s += ((a[:, None] >= T[M["day"]]) & (r < 0)[:, None]).mean(1) / len(Ls)
    s *= M["ok"]
    p = maximum_filter1d(s, size=H, origin=(H - 1) // 2, mode="constant")          # the maximum of t-H+1 .. t
    p[M["closed"]] = 0.0                                                           # sold before a never-scored block begins
    p[:-2][M["closed"][2:]] = 0.0
    return p


def evaluate(M, p, cost=10e-4):
    """Net returns by minute and by day of an account that holds the coins between two changes of the position. (Until 04:20 this summed minute
    returns, which adds about half the realised variance; the independent check found it: REPORT.md, "Corrections".)"""
    x = account(p, M["o"], cost)
    return x, np.expm1(np.bincount(M["day"], np.log1p(x)))


def episodes(x, start):
    """The compounded return of every episode: from its first minute to the next one's."""
    return np.expm1(np.add.reduceat(np.log1p(x), start))


def stats(d):
    eq = np.cumprod(1 + d)
    yrs = len(d) / 365.25
    return dict(cagr=float(eq[-1] ** (1 / yrs) - 1), sharpe=float(d.mean() / d.std() * math.sqrt(365.25)), max_dd=float((1 - eq / np.maximum.accumulate(np.maximum(eq, 1))).max()))


if __name__ == "__main__":
    B, N = market("bitstamp"), market("binance")
    TH = {L: thresholds(B, L) for L in (60, 120, 240)}
    TN = {L: thresholds(N, L, days=60) for L in (60, 120, 240)}
    dy = np.array([B["year"][np.searchsorted(B["day"], k)] for k in range(int(B["day"][-1]) + 1)])
    # a check of the filter: the plain definition on a slice
    s = np.random.default_rng(0).random(3000)
    f = maximum_filter1d(s, size=240, origin=(240 - 1) // 2, mode="constant")
    assert all(f[t] == s[max(0, t - 239):t + 1].max() for t in range(0, 3000, 37)), "the filter looks ahead"
    out = {}
    for name, (Ls, H) in VARIANTS.items():
        p = ladder(B, TH, Ls, H)
        x, d = evaluate(B, p)
        w = dy >= 2018
        ep = int(((p > 0) & (np.concatenate([[0], p[:-1]]) == 0)).sum())
        by = {int(y): round(float(np.prod(1 + d[dy == y]) - 1), 3) for y in range(2018, 2026)}
        xn, dn = evaluate(N, ladder(N, TN, Ls, H))
        z = evaluate(B, p, 0.0)[1]
        out[name] = dict(since2018=stats(d[w]), since2023=stats(d[dy >= 2023]), cost0=stats(z[w]), exposure=float(p.mean()), episodes=ep, by_year=by, binance=float(np.prod(1 + dn) - 1))
        q = out[name]
        print(f"{name:14s} 2018-2025: " + "  ".join(f"{k} {v:+.2f}" for k, v in q["since2018"].items()) + " | 2023-2025: " + "  ".join(f"{k} {v:+.2f}" for k, v in q["since2023"].items())
              + f" | in the market {q['exposure']:.1%}, episodes {ep}, Binance year {q['binance']:+.1%}\n{'':14s} by year {by}")
        np.save(HERE / f"out/ladder_{len(Ls)}_{H}.npy", d)
    # buy and hold on the same days
    hold = np.ones(len(N["o"]))
    hold[N["closed"]] = 0.0
    hold[:-2][N["closed"][2:]] = 0.0
    d = evaluate(B, np.ones(len(B["o"])))[1]
    out["buy and hold"] = dict(since2018=stats(d[dy >= 2018]), since2023=stats(d[dy >= 2023]), binance=float(np.prod(1 + evaluate(N, hold)[1]) - 1))
    print("buy and hold", out["buy and hold"])
    json.dump(out, open(HERE / "out/ladder.json", "w"), indent=1)
