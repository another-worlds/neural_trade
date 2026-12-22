"""tail_reversal_s1: could the walk-forward's profit be luck among 225 rules? The whole procedure (all rules, the yearly choice,
the pooled result) is repeated on the same trades moved in time by a random number of days, together for every rule, so the
rules keep their number, spacing, clock times and mutual correlation, and only the link between a move and what follows is
cut. python reality.py [draws] -> out/reality.json
"""
import json
import sys

import numpy as np

from run import HERE, HS, LS, QS, SIDES, market, thresholds, trades

COST = 20e-4
B = market("bitstamp")
o, yr, n = B["o"], B["year"], len(B["o"])
R = []
for L in LS:
    r, a, T = thresholds(B, L)
    for iq in range(len(QS)):
        thr = T[B["day"], iq]
        for H in HS:
            for s in SIDES:
                t, _ = trades(B, r, a, thr, H, s)
                R.append((t, -np.sign(r[t]), H))


def walk(shift):
    """Pooled net per trade of the yearly choice, the trades moved by ``shift`` minutes (the choice sees moved trades too)."""
    per = []
    for t, side, H in R:
        i = (t + shift) % (n - 1500)
        per.append(side * (o[i + 1 + H] / o[i + 1] - 1.0) - COST)
    got = []
    for Y in range(2019, 2026):
        best, bt = None, -99.0
        for j, (t, side, H) in enumerate(R):
            w = DONE[j] < Y
            if CNT[j][Y] < 40:
                continue
            p = per[j][w]
            s = p.std(ddof=1)
            v = p.mean() / (s / np.sqrt(len(p))) if s > 0 else -99
            if v > bt:
                best, bt = j, v
        got.append(per[best][YR[best] == Y])
    x = np.concatenate(got)
    return float(x.mean()), len(x), float(x.sum())


YR = [yr[t] for t, _, _ in R]
DONE = [yr[t + 1 + H] for t, _, H in R]                                    # the choice sees only trades closed before the year
CNT = [{Y: int((y < Y).sum()) for Y in range(2019, 2026)} for y in DONE]
real = walk(0)
rng = np.random.default_rng(5)
draws = int(sys.argv[1]) if len(sys.argv) > 1 else 300
sh = [walk(int(rng.integers(20, 2900)) * 1440) for _ in range(draws)]
m, s = np.array([x[0] for x in sh]), np.array([x[2] for x in sh])
out = dict(real_net_bps=1e4 * real[0], real_n=real[1], real_sum=real[2], draws=draws,
           null_net_bps=[1e4 * float(np.percentile(m, q)) for q in (5, 50, 95, 99)], p_mean=float((1 + (m >= real[0]).sum()) / (draws + 1)),
           p_sum=float((1 + (s >= real[2]).sum()) / (draws + 1)), null=[1e4 * float(v) for v in m])
json.dump(out, open(HERE / "out/reality.json", "w"))
print({k: v for k, v in out.items() if k != "null"})
