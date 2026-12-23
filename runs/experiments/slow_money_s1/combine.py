"""slow_money_s1: a slow core (the walk-forward manual search) plus the crash-rebound overlay of tail_reversal_s1 (its own
walk-forward trades), which spends only the cash the core leaves free. 10 bps per side for both. python combine.py
"""
import json
import math

import numpy as np

from engine import HERE, bars, pnl, stats

B = bars("bitstamp")
z = np.load(HERE / "out_rules_pos.npz")
with np.load(HERE.parent / "tail_reversal_s1/out/walk_forward.npz") as w:
    tm, gross, hold = w["minute"], w["gross"], w["hold"]
W = B["year"] >= 2019
ix = np.searchsorted(B["b"], tm // 15)                     # the 15-minute bar of each signal
o = B["open"]


def overlay(core):
    """Bar returns of the overlay: the trade's own minute-level profit, booked over the bars it is open, sized by free cash."""
    x = np.zeros(len(o))
    for i, g, h in zip(ix, gross, hold):
        n = max(int(h // 15), 1)
        size = 1.0 - core[i]
        x[i + 1:i + 1 + n] += size * (g - 20e-4) / n
    return x


out = {}
f = lambda s: "  ".join(f"{k} {v:+.2f}" for k, v in s.items() if k != "total")  # noqa: E731
rng = np.random.default_rng(0)
day = np.arange(W.sum()) // 96
for name in ("buy and hold", "hold @0.4", "manual search, best 1", "manual search, best 5", "manual search, best 20"):
    core = z[name].astype(float)
    a = pnl(core, B["r"])
    b = a + overlay(core)
    A, C = stats(a[W]), stats(b[W])
    da, db = np.bincount(day, a[W]), np.bincount(day, b[W])
    # block bootstrap of the difference of the annual Sharpe ratios, blocks of 20 days
    nb = len(da) // 20
    sh = lambda d: d.mean() / d.std() * math.sqrt(365.25)  # noqa: E731
    D = []
    for _ in range(2000):
        i = (rng.integers(0, nb, nb)[:, None] * 20 + np.arange(20)).ravel()
        D.append(sh(db[i]) - sh(da[i]))
    lo, hi = np.percentile(D, [2.5, 97.5])
    by = {int(y): (round(stats(a[B["year"] == y])["total"], 2), round(stats(b[B["year"] == y])["total"], 2)) for y in range(2019, 2026)}
    out[name] = dict(core=A, with_overlay=C, sharpe_gain=[C["sharpe"] - A["sharpe"], float(lo), float(hi)], by_year=by)
    print(f"{name:24s} core          {f(A)}\n{'':24s} with overlay  {f(C)}   Sharpe gain {C['sharpe'] - A['sharpe']:+.2f} [{lo:+.2f}, {hi:+.2f}]\n{'':24s} by year (core, with overlay) {by}")
x = overlay(np.zeros(len(o)))
out["overlay alone"] = stats(x[W])
print(f"{'overlay alone':24s} {f(out['overlay alone'])}")
json.dump(out, open(HERE / "combine.json", "w"), indent=1)
