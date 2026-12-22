"""tail_reversal_s1: is the ladder luck, where does it earn, and what does it add to a slow core? python ladder_check.py -> out/ladder_check.json"""
import json
import math
import sys

import numpy as np

from ladder import evaluate, ladder, stats
from run import HERE, market, thresholds

sys.path.insert(0, str(HERE.parent / "slow_money_s1"))
import engine  # noqa: E402

B = market("bitstamp")
TH = {L: thresholds(B, L) for L in (120, 240)}
dy = np.array([B["year"][np.searchsorted(B["day"], k)] for k in range(int(B["day"][-1]) + 1)])
out = {}
P = {"4 h": ladder(B, TH, (240,), 240), "2 + 4 h": ladder(B, TH, (120, 240), 240)}
rng = np.random.default_rng(0)
for name, p in P.items():
    x, d = evaluate(B, p)
    # episodes: from the first signal to the end of the hold; their net profit in percent of the capital
    on = p > 0
    start = np.flatnonzero(on & ~np.concatenate([[False], on[:-1]]))
    ep = np.array([x[a:b].sum() for a, b in zip(start, np.concatenate([start[1:], [len(x)]]))])
    yr = B["year"][start]
    day = B["day"][start]
    # one unit per calendar week, so that a long crash counts once; signs flipped at random under "no edge before costs"
    g = evaluate(B, p, 0.0)[0]
    eg = np.array([g[a:b].sum() for a, b in zip(start, np.concatenate([start[1:], [len(x)]]))])
    wk = np.bincount(day // 7, eg)
    wk = wk[wk != 0]
    cost = eg.sum() - ep.sum()
    null = (rng.choice([-1.0, 1.0], (20000, len(wk))) * wk).sum(1) - cost
    boot = np.array([wk[rng.integers(0, len(wk), len(wk))].sum() for _ in range(10000)]) - cost
    s = np.sort(ep)[::-1]
    r = dict(episodes=len(ep), weeks=len(wk), net_sum=float(ep.sum()), gross_sum=float(eg.sum()), cost_sum=float(cost), ci=[float(np.percentile(boot, q)) for q in (2.5, 97.5)],
             p_sign=float((null >= ep.sum()).mean()), won=float((ep > 0).mean()), without_best_10=float(s[10:].sum()), worst=float(ep.min()), best=float(ep.max()),
             by_year={int(y): dict(n=int((yr == y).sum()), net=round(float(ep[yr == y].sum()), 3)) for y in range(2017, 2026)})
    # one and five minutes late, and dearer trading
    for k in (1, 5, 15):
        r[f"late_{k}"] = stats(evaluate(B, np.concatenate([np.zeros(k), p[:-k]]))[1][dy >= 2018])
    for c in (15e-4, 20e-4, 30e-4):
        r[f"cost_{c * 1e4:.0f}"] = stats(evaluate(B, p, c)[1][dy >= 2018])
    out[name] = r
    print(name, json.dumps(r))
# the slow core plus the ladder in the cash the core leaves free
E = engine.bars("bitstamp")
z = np.load(HERE.parent / "slow_money_s1/out_rules_pos.npz")
sh = lambda d: d.mean() / d.std() * math.sqrt(365.25)  # noqa: E731
w = dy >= 2019
for core in ("buy and hold", "hold @0.4", "manual search, best 5"):
    c = z[core].astype(float)
    dc = np.bincount((E["b"] * 15 - B["m"][0]) // 1440, engine.pnl(c, E["r"]), minlength=len(dy))[: len(dy)]
    i = np.searchsorted(E["b"], (B["m"] + 1) // 15 - 1, side="right") - 1                # the newest closed 15-minute bar
    free = 1.0 - np.where(i >= 0, c[np.maximum(i, 0)], 0.0)
    do = evaluate(B, P["2 + 4 h"] * free)[1]
    a, b = dc[w], (dc + do)[w]
    D, nb = [], len(a) // 20
    for _ in range(4000):
        j = (rng.integers(0, nb, nb)[:, None] * 20 + np.arange(20)).ravel()
        D.append(sh(b[j]) - sh(a[j]))
    out["core: " + core] = dict(core=stats(a), both=stats(b), gain=[float(sh(b) - sh(a)), *[float(np.percentile(D, q)) for q in (2.5, 97.5)]],
                                by_year={int(y): [round(float(np.prod(1 + v[dy == y]) - 1), 2) for v in (dc, dc + do)] for y in range(2019, 2026)})
    q = out["core: " + core]
    print(f"{core:22s} core {q['core']} both {q['both']} Sharpe gain {q['gain']} by year {q['by_year']}")
json.dump(out, open(HERE / "out/ladder_check.json", "w"), indent=1)
