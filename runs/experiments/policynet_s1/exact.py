"""policynet_s1: second checks of the follow-up, after its results. python exact.py -> out/exact.json
1. Every number again with an account that holds its coins between two trades (engine.account), not with summed returns.
2. The differences year by year, and without each year in turn.
3. Is the gain of the products only volatility scaling? The networks without products, their position times min(1, 0.4 / volatility of the
   last 20 days): the known manual trick (slow_money_s1, "hold @0.4")."""
import json

import numpy as np

import data
from engine import account, stats
from followup import ARMS, B, H, W, YEARS, _rep, band, diff, ensemble, sh

day = _rep.day
PAIRS = (("F1", "prod", "learned", 10), ("F2", "prod", "learned", 0), ("F3", "prodf", "frozen", 10), ("F4", "prod", "manual search, best 5", 10),
         ("prodf - frozen", "prodf", "frozen", 0), ("prod - tanh", "prod", "tanh", 10), ("learned - frozen", "learned", "frozen", 10), ("learned - frozen", "learned", "frozen", 0),
         ("prod - prodf", "prod", "prodf", 10), ("prod - prodf", "prod", "prodf", 0), ("prodf - manual", "prodf", "manual search, best 5", 10), ("prodf - buy and hold", "prodf", "buy and hold", 10),
         ("prodf - frozen x vol", "prodf", "frozen x vol", 10), ("prodf - frozen x vol", "prodf", "frozen x vol", 0), ("prod - learned x vol", "prod", "learned x vol", 10),
         ("frozen x vol - frozen", "frozen x vol", "frozen", 10), ("prodf x vol - prodf", "prodf x vol", "prodf", 10), ("frozen x vol - manual", "frozen x vol", "manual search, best 5", 10))


if __name__ == "__main__":
    z = np.load(data.HERE.parent / "slow_money_s1/out_rules_pos.npz")
    P = {k: z[k].astype(float) for k in ("buy and hold", "hold @0.4", "manual search, best 5")}
    slow = np.minimum(1.0, 0.4 / np.exp(data.load("bitstamp")[1][: len(H["r"])]))
    for a in ARMS:
        p = ensemble(a)[0]
        P[a] = data.to_bars(H, B, band(p))
        if a in ("learned", "frozen", "prodf"):
            P[a + " x vol"] = data.to_bars(H, B, band(p * slow))
    yr = B["year"][W][:: 96][: day[-1] + 1]
    out, X = dict(rows={}, tests={}, by_year={}), {}
    for k, p in P.items():
        for c in (0, 10):
            x = account(p, B["open"], c * 1e-4)
            X[k, c] = np.expm1(np.bincount(day, np.log1p(x[W])))
            out["rows"].setdefault(k, {})[f"cost {c}"] = stats(x[W], p[W])
        s = out["rows"][k]["cost 10"]
        out["by_year"][k] = {int(y): round(float(np.prod(1 + X[k, 10][yr == y]) - 1), 3) for y in YEARS}
        print(f"{k:24s} " + "  ".join(f"{q} {v:+.2f}" for q, v in s.items() if q != "total") + f"  at cost 0: {out['rows'][k]['cost 0']['sharpe']:.2f} | {out['by_year'][k]}")
    for t, a, b, c in PAIRS:
        d = diff(X[a, c], X[b, c])
        d["by_year"] = {int(y): round(float(sh(X[a, c][yr == y]) - sh(X[b, c][yr == y])), 2) for y in YEARS}
        d["without_a_year"] = {int(y): round(float(sh(X[a, c][yr != y]) - sh(X[b, c][yr != y])), 2) for y in YEARS}
        n = d["without_2021"] = diff(X[a, c][yr != 2021], X[b, c][yr != 2021])
        out["tests"][f"{t} at {c}"] = d
        print(f"{t:22s} {c:2d} bps: {d['diff']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]  by year {list(d['by_year'].values())}  without it {list(d['without_a_year'].values())}"
              f"  without 2021 [{n['lo']:+.2f}, {n['hi']:+.2f}]")
    json.dump(out, open(data.HERE / "out/exact.json", "w"), indent=1)
