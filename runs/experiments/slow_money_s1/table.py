"""slow_money_s1: the table of REPORT.md with an account that holds its coins (engine.account), and two questions about the search: is a choice by
past Sharpe better than a random choice among the same 188 rules, and is the result better than buying and holding? python table.py -> table.json"""
import json
import math

import numpy as np

from engine import HERE, account, bars, stats
from rules import all_rules

B = bars("bitstamp")
W, YEARS = B["year"] >= 2019, range(2019, 2026)
day = np.arange(W.sum()) // 96
yr = B["year"][W][::96][: day[-1] + 1]
sh = lambda d: float(d.mean() / d.std() * math.sqrt(365.25))  # noqa: E731
daily = lambda x: np.expm1(np.bincount(day, np.log1p(x[W])))  # noqa: E731
z, old = np.load(HERE / "out_rules_pos.npz"), json.load(open(HERE / "rules.json"))


def boot(a, b, reps=4000):
    """Difference of the annual Sharpe ratios and its 95% interval, blocks of 20 days."""
    nb, r, D = len(a) // 20, np.random.default_rng(0), []
    for _ in range(reps):
        i = (r.integers(0, nb, nb)[:, None] * 20 + np.arange(20)).ravel()
        D.append(sh(a[i]) - sh(b[i]))
    return [sh(a) - sh(b), *[float(np.percentile(D, q)) for q in (2.5, 97.5)]]


out, X = dict(rows={}, against_hold={}), {}
for k in z.files:
    k0 = k.replace("_", "/") if k.replace("_", "/") in old["walk"] else k
    p, r = z[k].astype(float), {}
    for c in (0, 10, 20):
        x = account(p, B["open"], c * 1e-4)
        X[k0, c] = daily(x)
        r[f"cost {c}"] = stats(x[W], p[W])
    r["by_year"] = {int(y): round(float(np.prod(1 + X[k0, 10][yr == y]) - 1), 3) for y in YEARS}
    r["since_2022"], r["without_2021"] = sh(X[k0, 10][yr >= 2022]), sh(X[k0, 10][yr != 2021])
    out["rows"][k0] = r
    s = r["cost 10"]
    print(f"{k0:24s} {s['cagr']:+.0%} a year, Sharpe {s['sharpe']:.2f}, drawdown {s['max_dd']:.0%}, turnover {s['turnover']:.0f}, in the market {s['exposure']:.0%}; at cost 0 / 20: {r['cost 0']['sharpe']:.2f} / {r['cost 20']['sharpe']:.2f}; "
          f"since 2022 {r['since_2022']:.2f}, without 2021 {r['without_2021']:.2f} | {r['by_year']}", flush=True)
for k in out["rows"]:
    if k != "buy and hold":
        out["against_hold"][k] = boot(X[k, 10], X["buy and hold", 10])
        print(f"  Sharpe of {k} - buy and hold: {out['against_hold'][k][0]:+.2f} [{out['against_hold'][k][1]:+.2f}, {out['against_hold'][k][2]:+.2f}]")
R = all_rules(B)
D = {k: daily(account(p.astype(float), B["open"])) for k, p in R.items()}
names, rng = list(D), np.random.default_rng(0)
M = np.array([D[k] for k in names])
ix = {k: i for i, k in enumerate(names)}
mix = lambda pick: sh(np.concatenate([M[pick[y]][:, yr == y].mean(0) for y in YEARS]))  # noqa: E731
for top in ("1", "5", "20"):
    mine = mix({y: [ix[k] for k in old["picks"][top][str(y)]] for y in YEARS})
    nul = np.array([mix({y: rng.choice(len(names), int(top), replace=False) for y in YEARS}) for _ in range(2000)])
    out[f"random picks of {top}"] = dict(chosen=mine, null=[float(np.percentile(nul, q)) for q in (5, 50, 95)], p=float((nul >= mine).mean()))
    print(f"best {top} by past Sharpe: {mine:.2f}; random {top} a year: median {np.median(nul):.2f}, 5% to 95% {np.percentile(nul, 5):.2f} to {np.percentile(nul, 95):.2f}; share of random choices at least as good {out[f'random picks of {top}']['p']:.3f}")
ins = np.array([sh(m) for m in M])
out["single_rules"] = dict(n=len(names), median=float(np.median(ins)), above_hold=float((ins > sh(X["buy and hold", 10])).mean()), best=[names[int(np.argmax(ins))], float(ins.max())])
print("single rules 2019-2025:", out["single_rules"])
json.dump(out, open(HERE / "table.json", "w"), indent=1)
