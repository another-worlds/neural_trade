"""tail_reversal_s1: attempts to break the crash-rebound rule. Exploratory, after run.py. python gauntlet.py -> out/gauntlet.json

The rule looked at: L 240, q 0.999, H 240, long only (the walk-forward's choice from 2022 on), plus its neighbours.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from run import HERE, HS, LS, QS, boot, market, thresholds, trades, tstat

COST = 20e-4
B, N = market("bitstamp"), market("binance")
out = {}
date = lambda M, t: str(pd.Timestamp(int(M["m"][t]) * 60, unit="s"))[:16]  # noqa: E731


def rule(M, L=240, q=.999, H=240, side="long", days=180, delay=0):
    r, a, T = thresholds(M, L, days)
    t, p = trades(M, r, a, T[M["day"], QS.index(q)], H, side, delay)
    return t, p, r


t, p, r = rule(B)
y = B["year"][t]
mon = B["m"][t] // 43200
print(f"rule 240/0.999/240 long, Bitstamp: {len(p)} trades, net {1e4 * (p.mean() - COST):+.0f} bps {np.round(1e4 * np.array(boot(p - COST, mon)))}, hit {np.mean(p > COST):.2f}, "
      f"median {1e4 * (np.median(p) - COST):+.0f}")
order = np.argsort(p)
print("worst trades:", [(date(B, t[i]), round(100 * r[t[i]], 1), round(100 * p[i], 1)) for i in order[:6]])
print("best trades: ", [(date(B, t[i]), round(100 * r[t[i]], 1), round(100 * p[i], 1)) for i in order[::-1][:6]])
for k in (1, 3, 5, 10):
    x = np.sort(p)[:-k]
    print(f"  without the best {k:2d}: net {1e4 * (x.mean() - COST):+.0f} bps, t {tstat(x - COST):.1f}")
# one trade per episode: only the first trade of any 3-day cluster
first = np.concatenate([[True], np.diff(B["m"][t]) > 3 * 1440])
print(f"  first trade of each episode only: {first.sum()} episodes, net {1e4 * (p[first].mean() - COST):+.0f}, t {tstat(p[first] - COST):.1f}; later trades: {(~first).sum()}, net {1e4 * (p[~first].mean() - COST):+.0f}")
out["by_year"] = {int(k): [int((y == k).sum()), round(1e4 * float((p[y == k] - COST).mean()), 1)] for k in np.unique(y)}
print("  by year (trades, net bps):", out["by_year"])
# when the entry is late, and how the rebound develops
o, n = B["o"], len(B["o"])
path = {}
for d in (0, 1, 2, 5, 15, 30, 60, 120, 240, 480, 1440):
    path[d] = round(1e4 * float(np.mean([o[min(i + 1 + d + 240, n - 1)] / o[min(i + 1 + d, n - 1)] - 1 for i in t]) - COST), 1)
print("  net bps by minutes of delay:", path)
grow = {h: round(1e4 * float(np.mean([o[min(i + 1 + h, n - 1)] / o[i + 1] - 1 for i in t])), 1) for h in (1, 5, 15, 30, 60, 120, 240, 480, 720, 1440, 2880)}
print("  gross bps after h minutes:", grow)
out.update(delay=path, growth=grow)
mae = [np.min(np.exp(B["lc"][i + 1:i + 242]) / o[i + 1]) - 1 for i in t]
print(f"  deepest loss inside a trade: median {100 * np.median(mae):.1f}%, worst {100 * np.min(mae):.1f}%")
out["mae"] = [float(x) for x in mae]
# shifted in time: the same trades k days later or earlier
sh = []
for k in list(range(-30, 0)) + list(range(1, 31)):
    i = t + k * 1440
    i = i[(i > 0) & (i + 242 < n)]
    sh.append(1e4 * float(np.mean(o[i + 241] / o[i + 1] - 1) - COST))
print(f"  the same clock times 1..30 days earlier or later: mean {np.mean(sh):+.0f}, highest {np.max(sh):+.0f} bps")
out["shift"] = sh
# plateau: neighbours in every parameter, and other history lengths of the threshold
pl = {}
for L in (180, 240, 300, 360, 480, 720):
    for H in (60, 120, 240, 480):
        a, b, _ = rule(B, L=L, H=H)
        w = B["year"][a] >= 2019
        pl[f"{L}/{H}"] = [int(w.sum()), round(1e4 * float(b[w].mean() - COST)), round(tstat(b[w] - COST), 1)]
print("  2019+ net bps by look-back / hold (trades, bps, t):", pl)
for days in (30, 90, 365):
    a, b, _ = rule(B, days=days)
    w = B["year"][a] >= 2019
    print(f"  threshold from {days} days: {w.sum()} trades, net {1e4 * (b[w].mean() - COST):+.0f}, t {tstat(b[w] - COST):.1f}")
out["plateau"] = pl
# deflated Sharpe of the walk-forward trades against the best of 225 random rules (Bailey and Lopez de Prado 2014)
from scipy.stats import kurtosis, norm, skew  # noqa: E402
with np.load(HERE / "out/walk_forward.npz") as z:
    w = z["gross"] - COST
res = json.load(open(HERE / "out/results.json"))
ts = np.array([g[-1] for g in res["grid"]])
nn = np.array([g[4] for g in res["grid"]])
sr = w.mean() / w.std(ddof=1)
v = np.var(ts / np.sqrt(nn), ddof=1)
eu = 0.5772156649
s0 = math.sqrt(v) * ((1 - eu) * norm.ppf(1 - 1 / 225) + eu * norm.ppf(1 - 1 / (225 * math.e)))
dsr = norm.cdf((sr - s0) * math.sqrt(len(w) - 1) / math.sqrt(1 - skew(w) * sr + (kurtosis(w, fisher=False) - 1) / 4 * sr * sr))
psr0 = norm.cdf(sr * math.sqrt(len(w) - 1) / math.sqrt(1 - skew(w) * sr + (kurtosis(w, fisher=False) - 1) / 4 * sr * sr))
print(f"walk-forward trades: Sharpe per trade {sr:.2f} (t {sr * math.sqrt(len(w)):.1f}); probability that it is above 0: {psr0:.4f}; above the best of 225 random rules ({s0:.2f}): {dsr:.3f}")
out.update(sr=sr, psr0=float(psr0), sr_best_random=s0, dsr=float(dsr))
# Binance year, neighbours, shorter threshold history
print("Binance 2025-10..2026-09 without the closed blocks:")
bn = {}
for L in (120, 240, 480):
    for q in (.99, .995, .998, .999):
        for days in (60,):
            a, b, rr = rule(N, L=L, q=q, days=days)
            bn[f"{L}/{q}"] = [len(b), round(1e4 * float(b.mean() - COST), 1) if len(b) else None]
print("  long, hold 240 (trades, net bps):", bn)
a, b, rr = rule(N, days=60)
print("  trades:", [(date(N, i), round(100 * rr[i], 1), round(100 * x, 2)) for i, x in zip(a, b)])
out["binance"] = bn
json.dump(out, open(HERE / "out/gauntlet.json", "w"), indent=1)
