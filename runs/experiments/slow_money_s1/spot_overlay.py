"""slow_money_s1: the crash overlay that a spot account can really trade. combine.py added all 94 trades of tail_reversal_s1, and 16 of them are
short sales; this study allows none. Here the yearly choice is repeated among the 75 purchase rules only, under three fills, and the
core is an account that holds its coins (engine.account). python spot_overlay.py -> spot_overlay.json"""
import json
import math
import sys

import numpy as np

from engine import HERE, account, bars, stats

sys.path.insert(0, str(HERE.parent / "tail_reversal_s1"))
from run import HS, LS, QS, market, thresholds, trades, tstat  # noqa: E402

COST = 20e-4
FILLS = {"next open": (0, ("o", "o", "o", "o")), "one minute late": (1, ("o", "o", "o", "o")), "worst prices": (0, ("h", "l", "l", "h"))}
B, E = market("bitstamp"), bars("bitstamp")
TH = {L: thresholds(B, L) for L in LS}
z = np.load(HERE / "out_rules_pos.npz")
W = E["year"] >= 2019
day = np.arange(W.sum()) // 96
sh = lambda d: d.mean() / d.std() * math.sqrt(365.25)  # noqa: E731


def walk(delay, fill):
    """The purchases of 2019..2025, the rule of a year chosen on the trades closed before it."""
    G = {}
    for L in LS:
        r, a, T = TH[L]
        for iq, q in enumerate(QS):
            for H in HS:
                G[(L, q, H)] = trades(B, r, a, T[B["day"], iq], H, "long", delay, fill)
    done = {k: B["year"][v[0] + 1 + delay + k[2]] for k, v in G.items()}
    T_, P_, H_, rule = [], [], [], {}
    for Y in range(2019, 2026):
        k = max(G, key=lambda k: tstat(G[k][1][done[k] < Y] - COST) if (done[k] < Y).sum() >= 40 else -99)  # noqa: B023
        t, p = G[k]
        w = B["year"][t] == Y
        rule[Y] = [*k, int(w.sum()), round(1e4 * float((p[w] - COST).mean()), 1) if w.any() else None]
        T_.append(t[w]), P_.append(p[w]), H_.append(np.full(int(w.sum()), k[2]))
    return np.concatenate(T_), np.concatenate(P_), np.concatenate(H_), rule


def overlay(core, t, p, h, delay, fill):
    """Bar returns of the purchases, each sized by the cash the core leaves free at its signal and marked at every bar's open while it is held
    (the first version spread a trade's result evenly over its bars, which hid the falls inside it)."""
    x, i, o, m = np.zeros(len(E["open"])), np.searchsorted(E["b"], B["m"][t] // 15), E["open"], B["m"]
    for a, k, g, n in zip(i, t + 1 + delay, p, h):
        j0, j1 = (int(np.searchsorted(E["b"], -(-m[q] // 15))) for q in (k, k + n))       # the first bar opens at or after the purchase and the sale
        v = np.append(o[j0:j1] / B[fill[0]][k] - 1.0 - COST / 2, g - COST)
        x[j0 - 2:j1 - 1] += (1.0 - core[max(a - 1, 0)]) * np.diff(v, prepend=0.0)           # x[j - 2] ends at the open of bar j; core[a - 1]: the newest decision at the signal
    return x


def gain(a, b, reps=4000):
    da, db = np.bincount(day, a[W]), np.bincount(day, b[W])
    nb, r, D = len(da) // 20, np.random.default_rng(0), []
    for _ in range(reps):
        i = (r.integers(0, nb, nb)[:, None] * 20 + np.arange(20)).ravel()
        D.append(sh(db[i]) - sh(da[i]))
    return [float(sh(db) - sh(da)), *[float(np.percentile(D, q)) for q in (2.5, 97.5)]]


out = {}
for name, (delay, fill) in FILLS.items():
    t, p, h, rule = walk(delay, fill)
    x = p - COST
    r = out[name] = dict(rules=rule, n=len(p), net_bps=1e4 * float(x.mean()), t=float(tstat(x)), since_2022=[int((B["year"][t] >= 2022).sum()), 1e4 * float(x[B["year"][t] >= 2022].mean())],
                         alone=stats(overlay(np.zeros(len(E["open"])), t, p, h, delay, fill)[W]), cores={})
    print(f"{name}: {r['n']} purchases, {r['net_bps']:+.0f} bps net (t {r['t']:.1f}); since 2022 {r['since_2022'][0]}, {r['since_2022'][1]:+.0f}; alone Sharpe {r['alone']['sharpe']:.2f}, a year {r['alone']['cagr']:+.1%}, drawdown {r['alone']['max_dd']:.0%}")
    print("   rules", rule)
    for core in ("hold @0.4", "manual search, best 1", "manual search, best 5", "manual search, best 20"):
        c = z[core].astype(float)
        a = account(c, E["open"])
        b = a + overlay(c, t, p, h, delay, fill)
        by = {int(y): [round(stats(v[E["year"] == y])["total"], 3) for v in (a, b)] for y in range(2019, 2026)}
        w22, w21 = E["year"] >= 2022, W & (E["year"] != 2021)
        q = r["cores"][core] = dict(core=stats(a[W]), both=stats(b[W]), gain=gain(a, b), by_year=by, since_2022=[stats(v[w22])["sharpe"] for v in (a, b)], without_2021=[stats(v[w21])["sharpe"] for v in (a, b)])
        print(f"   {core:24s} Sharpe {q['core']['sharpe']:.2f} -> {q['both']['sharpe']:.2f}, gain {q['gain'][0]:+.2f} [{q['gain'][1]:+.2f}, {q['gain'][2]:+.2f}]; a year {q['core']['cagr']:.0%} -> {q['both']['cagr']:.0%}; drawdown "
              f"{q['core']['max_dd']:.0%} -> {q['both']['max_dd']:.0%}; since 2022 {q['since_2022'][0]:.2f} -> {q['since_2022'][1]:.2f}; without 2021 {q['without_2021'][0]:.2f} -> {q['without_2021'][1]:.2f}")
json.dump(out, open(HERE / "spot_overlay.json", "w"), indent=1)
