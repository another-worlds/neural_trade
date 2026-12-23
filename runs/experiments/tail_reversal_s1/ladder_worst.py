"""tail_reversal_s1, follow-up: the ladder with market orders at the worst prices of their minute (every purchase at its high, every sale at its low),
10 bps per side on top, for an account that holds its coins. python ladder_worst.py -> out/ladder_worst.json"""
import json

import numpy as np

from ladder import VARIANTS, evaluate, ladder, stats
from run import HERE, market, thresholds

B = market("bitstamp")
TH = {L: thresholds(B, L) for L in (60, 120, 240)}
dy = np.array([B["year"][np.searchsorted(B["day"], k)] for k in range(int(B["day"][-1]) + 1)])
o, up, dn = B["o"], B["h"] / B["o"] - 1.0, 1.0 - B["l"] / B["o"]


def account_worst(p, cost):
    """engine.account with a price of its own for every trade: ``cost`` plus the distance from the minute's open to its high (buying) or low."""
    n, x, w = len(o), np.zeros(len(o)), 0.0
    i = np.flatnonzero(np.diff(p, prepend=0.0) != 0)
    i = i[i < n - 2]
    for a, b in zip(i, np.append(i[1:], n - 2)):
        q = float(p[a])
        fee = abs(q - w) * (cost + (up if q > w else dn)[a + 1])
        w = 0.0
        if q > 0:
            v = 1.0 + q * (o[a + 2:b + 2] / o[a + 1] - 1.0)
            x[a:b] = v / np.concatenate([[1.0], v[:-1]]) - 1.0
            w = q * o[b + 1] / o[a + 1] / v[-1]
        x[a] = (1.0 + x[a]) * (1.0 - fee) - 1.0
    return x


out = {}
for name, (Ls, H) in VARIANTS.items():
    p = ladder(B, TH, Ls, H)
    d = np.expm1(np.bincount(B["day"], np.log1p(account_worst(p, 10e-4))))
    base = evaluate(B, p)[1]
    out[name] = dict(worst=dict(since2018=stats(d[dy >= 2018]), since2023=stats(d[dy >= 2023])), open=dict(since2018=stats(base[dy >= 2018]), since2023=stats(base[dy >= 2023])),
                     by_year={int(y): round(float(np.prod(1 + d[dy == y]) - 1), 3) for y in range(2018, 2026)})
    q = lambda s: f"{s['cagr']:+.1%} Sh {s['sharpe']:.2f} DD {s['max_dd']:.0%}"  # noqa: E731
    print(f"{name:14s} next open: {q(out[name]['open']['since2018'])}, since 2023 {q(out[name]['open']['since2023'])} | worst prices: {q(out[name]['worst']['since2018'])}, since 2023 {q(out[name]['worst']['since2023'])} | {out[name]['by_year']}", flush=True)
json.dump(out, open(HERE / "out/ladder_worst.json", "w"), indent=1)
