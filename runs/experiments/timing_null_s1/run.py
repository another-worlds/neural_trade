"""timing_null_s1: see SPEC.md. python run.py -> prints, out/report.json, out/null.json (the Sharpe ratios of all shifts for the two tests)"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "slow_money_s1"), str(HERE.parent / "policynet_s1")]
import data  # noqa: E402
from engine import pnl, stats  # noqa: E402
from followup import ARMS, B, H, W, band, ensemble  # noqa: E402

DAY, COST, MIN_SHIFT = 96, 10e-4, 90
TESTS = {"N1": "manual search, best 5", "N2": "prodf"}


def table(p, r):
    """Net daily return for every pair (day of the position, day of the market): cost of the position's own day, gross of the pair."""
    n = len(p) // DAY
    P, R = p[: n * DAY].reshape(n, DAY), r[: n * DAY].reshape(n, DAY)
    fee = COST * np.abs(np.diff(p[: n * DAY], prepend=p[n * DAY - 1])).reshape(n, DAY).sum(1)      # the series is closed into a ring
    return P @ R.T - fee[:, None]


def shifted(G):
    """Row s: the daily net returns with the positions of s days earlier."""
    n = len(G)
    d = np.arange(n)
    return np.stack([G[(d - s) % n, d] for s in range(n)])


def score(X):
    eq = np.cumprod(1.0 + X, axis=1)
    return X.mean(1) / X.std(1) * math.sqrt(365.25), (1.0 - eq / np.maximum(np.maximum.accumulate(eq, axis=1), 1.0)).max(1)


def judge(p, r):
    X = shifted(table(p, r))
    sharpe, dd = score(X)
    k = np.arange(MIN_SHIFT, len(X) - MIN_SHIFT)
    n, moments = len(p) // DAY * DAY, (np.mean(p * r) - np.mean(p) * np.mean(r)) * DAY * 365.25
    q = np.percentile(sharpe[k], [5, 50, 95])
    return dict(sharpe=float(sharpe[0]), p=float((1 + np.sum(sharpe[k] >= sharpe[0])) / (1 + len(k))), null=[float(x) for x in q], max_dd=float(dd[0]), p_dd=float((1 + np.sum(dd[k] <= dd[0])) / (1 + len(k))),
                null_dd=float(np.median(dd[k])), shifts=len(k), moments_a_year=float(moments), exposure=float(p[:n].mean()), arithmetic_return=float(X[0].mean() * 365.25)), sharpe


if __name__ == "__main__":
    z = np.load(HERE.parent / "slow_money_s1/out_rules_pos.npz")
    P = {k: z[k].astype(float) for k in ("hold @0.4", "manual search, best 1", "manual search, best 5", "manual search, best 20")}
    P.update({a: data.to_bars(H, B, band(ensemble(a)[0])) for a in ARMS})
    late = W & (B["year"] >= 2022)
    out, null = dict(rows={}, tests={}), {}
    for k, p in P.items():
        want = stats(pnl(p, B["r"])[W])["sharpe"]
        a, s = judge(p[W], B["r"][W])
        assert abs(a["sharpe"] - want) < .02, (k, a["sharpe"], want)                                # ddof, the ring's one trade and the last part of a day
        out["rows"][k] = dict(all=a, since_2022=judge(p[late], B["r"][late])[0])
        b = out["rows"][k]["since_2022"]
        print(f"{k:24s} Sharpe {a['sharpe']:.2f}, random moments {a['null'][1]:.2f} [{a['null'][0]:.2f}, {a['null'][2]:.2f}], p {a['p']:.3f} | drawdown {a['max_dd']:.0%}, random {a['null_dd']:.0%}, p {a['p_dd']:.3f}"
              f" | from the moments {a['moments_a_year']:+.1%} of {a['arithmetic_return']:+.1%} a year, exposure {a['exposure']:.0%} | since 2022: {b['sharpe']:.2f}, random {b['null'][1]:.2f}, p {b['p']:.3f}")
        for t, name in TESTS.items():
            if name == k:
                out["tests"][t] = dict(series=k, p=a["p"], passed=bool(a["p"] < .025))
                null[t] = [round(float(x), 4) for x in s[MIN_SHIFT:-MIN_SHIFT]]
    for t, v in out["tests"].items():
        print(f"{t} {v['series']}: p {v['p']:.4f} {'PASSES' if v['passed'] else 'fails'}")
    json.dump(out, open(HERE / "out/report.json", "w"), indent=1)
    json.dump(null, open(HERE / "out/null.json", "w"))
