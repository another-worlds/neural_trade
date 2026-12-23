"""tail_reversal_s1: three attacks asked for by the reviewing session: seams and holes of the file, a null as violent as the trades, and the
worst fills. For the 94 walk-forward trades and for the ladder. python stress.py -> out/stress.json"""
import json
import sys

import numpy as np
import pandas as pd

from ladder import ladder, stats
from run import HERE, QS, market, thresholds

sys.path.insert(0, str(HERE.parent / "deep_history_s1"))
import prep  # noqa: E402
from timefix import seam_regions, to_utc  # noqa: E402

B = market("bitstamp")
df, miss = prep.load("bitstamp")
hi, lo, vol, o, c = (df[k].to_numpy(float) for k in ("high", "low", "volume", "open", "close"))
m0 = B["m"][0]
dead = miss | (vol <= 0)
Cm, Cd = np.concatenate([[0], np.cumsum(miss)]), np.concatenate([[0], np.cumsum(dead)])
seam = np.zeros(len(o), bool)
for a, b in seam_regions(range(2016, 2026)):
    u = to_utc(pd.DatetimeIndex([a, b]), "bitstamp")
    i, j = (int(x.value // 60_000_000_000) - m0 for x in u)
    seam[max(i - 360, 0):max(j + 360, 0)] = True                                       # six hours around every artificial jump
COST = 20e-4
out = {}
z = np.load(HERE / "out/walk_forward.npz")
t, g, H = z["minute"] - m0, z["gross"], z["hold"]
ch = json.load(open(HERE / "out/results.json"))["chosen"]
yr, mon = B["year"][t], B["m"][t] // (1440 * 30)
rule = {int(y): v["rule"] for y, v in ch.items()}
e, x = t + 1, t + 1 + H
net = lambda v: dict(n=len(v), net_bps=round(1e4 * float(np.mean(v) - COST), 1), ci=[round(1e4 * (q - COST), 1) for q in boot_raw(v)]) if len(v) > 5 else dict(n=len(v))  # noqa: E731


def boot_raw(v, w=None):
    r = np.random.default_rng(0)
    b = np.asarray(v)[r.integers(0, len(v), (4000, len(v)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


# 1. the file: seams, missing minutes, minutes without a trade, single bad prints
wmiss = np.array([Cm[b + 1] - Cm[a - 240] for a, b in zip(t, x)])
wdead = np.array([(Cd[b + 1] - Cd[a - 240]) / (b + 241 - a) for a, b in zip(t, x)])
one = np.abs(np.diff(np.log(c), prepend=np.log(c[0])))
drop = np.abs(np.log(c[t] / c[t - 240]))
big = np.array([one[a - 239:a + 1].max() for a in t]) / drop                            # the largest single minute against the whole drop
snap = np.array([(c[a + 1] / c[a] - 1) for a in t]) / drop                                # how much of the drop comes back in one minute
out["file"] = dict(near_a_seam=int(seam[t].sum()), with_missing_minutes=int((wmiss > 0).sum()), entry_or_exit_without_volume=int((dead[e] | dead[x]).sum()),
                   share_dead_median=float(np.median(wdead)), share_dead_max=float(wdead.max()), one_minute_over_half_of_the_drop=int((big > .5).sum()), back_over_20pct_in_a_minute=int((snap > .2).sum()),
                   all=net(g), away_from_seams=net(g[~seam[t]]), no_missing=net(g[wmiss == 0]), traded_fills=net(g[~(dead[e] | dead[x])]), under_2pct_dead=net(g[wdead < .02]),
                   no_big_print=net(g[big <= .5]), all_clean=net(g[~seam[t] & (wmiss == 0) & ~(dead[e] | dead[x]) & (big <= .5)]))
# 2. as violent, but not after a drop: random sides; buying after a rise of the same size; buying at minutes with the same 4-hour range
rng = np.random.default_rng(1)
raw = o[x] / o[e] - 1.0
flips = (rng.choice([-1.0, 1.0], (20000, len(t))) * raw).mean(1) - COST
out["violent"] = dict(random_sides=dict(p95=round(1e4 * float(np.percentile(flips, 95)), 1), p=float((flips >= g.mean() - COST).mean())))
up, dn = [], []
R = {L: thresholds(B, L) for L in {v[0] for v in rule.values()} | {120, 240}}
for y, (L, q, h, side) in rule.items():
    r, a, T = R[L]
    thr = T[B["day"], QS.index(q)]
    for sgn, box in ((1, up), (-1, dn)):
        idx, last = np.flatnonzero((a >= thr) & (np.sign(r) == sgn) & B["ok"] & (B["year"] == y)), -1
        for i in idx:
            if i > last and i + 1 + h < len(o):
                box.append(o[i + 1 + h] / o[i + 1] - 1.0)
                last = i + 1 + h
out["violent"]["buy_after_equal_rise"], out["violent"]["buy_after_equal_drop"] = net(np.array(up)), net(np.array(dn))
rngs = pd.Series(np.log(hi)).rolling(240).max().to_numpy() - pd.Series(np.log(lo)).rolling(240).min().to_numpy()
r240 = R[240][0]
rand, lost = [], 0
for i, h in zip(t, H):
    a, b = max(i - 365 * 1440, 0), min(i + 365 * 1440, len(o) - 1500)
    w = np.arange(a, b, 3)
    w = w[(np.abs(np.log(rngs[w] / rngs[i])) < .20) & (r240[w] > -.25 * rngs[w]) & B["ok"][w]]      # the same range, but no fall behind it
    if len(w) < 5:
        lost += 1
        continue
    k = rng.choice(w, 400)
    rand.append(o[k + 1 + h] / o[k + 1] - 1.0)
rand = np.array(rand)
out["violent"]["same_range_no_fall"] = dict(matched=len(rand), without_a_match=lost, net_bps=round(1e4 * float(rand.mean() - COST), 1),
                                            p95_of_mean=round(1e4 * float(np.percentile(rand.mean(0) - COST, 95)), 1), p=float((rand.mean(0) >= g.mean()).mean()))
# 3. the worst fills of the entry and exit minutes, and what could be bought
sgn = np.sign(g * raw) * 1.0
worst = np.where(sgn >= 0, lo[x] / hi[e] - 1.0, -(hi[x] / lo[e] - 1.0))
mid = np.where(sgn >= 0, 1, -1) * ((hi[x] + lo[x] + o[x] + c[x]) / (hi[e] + lo[e] + o[e] + c[e]) - 1.0)
out["fills"] = dict(worst=net(worst), average_price_of_the_minute=net(mid), entry_minute_range_bps=round(1e4 * float(np.median(hi[e] / lo[e] - 1)), 1),
                    usd_traded_in_the_entry_minute=dict(median=float(np.median(vol[e] * o[e])), p10=float(np.percentile(vol[e] * o[e], 10))),
                    shorts=int((sgn < 0).sum()), longs_only=net(g[sgn >= 0]))
# the ladder under the same attacks
dy = np.array([B["year"][np.searchsorted(B["day"], k)] for k in range(int(B["day"][-1]) + 1)])
rr = np.zeros(len(o))
rr[:-2] = o[2:] / o[1:-1] - 1.0
eb, es = np.zeros(len(o)), np.zeros(len(o))
eb[:-1], es[:-1] = hi[1:] / o[1:] - 1.0, 1.0 - lo[1:] / o[1:]
out["ladder"] = {}
for name, Ls in (("4 h", (240,)), ("2 + 4 h", (120, 240))):
    row = {}
    for lab, ok in (("as it is", None), ("away from seams, no missing or dead minute in 4 h", ~seam & (np.concatenate([np.zeros(240), Cd[241:] - Cd[1:-240]]) == 0))):
        p = ladder(B if ok is None else dict(B, ok=B["ok"] & ok), R, Ls, 240)
        dp = np.diff(p, prepend=0.0)
        base = p * rr - 10e-4 * np.abs(dp)
        w = dy >= 2018
        day = lambda v: np.bincount(B["day"], v)  # noqa: E731
        row[lab] = dict(base=stats(day(base)[w]), worst_fills=stats(day(base - np.maximum(dp, 0) * eb - np.maximum(-dp, 0) * es)[w]),
                        worst_fills_since_2023=stats(day(base - np.maximum(dp, 0) * eb - np.maximum(-dp, 0) * es)[dy >= 2023]))
    out["ladder"][name] = row
json.dump(out, open(HERE / "out/stress.json", "w"), indent=1)
for k, v in out.items():
    print(k)
    for a, b in v.items():
        print("   ", a, json.dumps(b))
