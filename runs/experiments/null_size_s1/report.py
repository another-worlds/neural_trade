"""null_size_s1: the tests of SPEC.md. python report.py -> prints, out/report.json"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / "out/samples.json"))
B = sorted({r["block"] for r in S})
N = len(S) // len(B)
TESTS = {("calibrated_quantile", "ret"): "Z1", ("calibrated_quantile", "sharpe"): "Z2", ("vol_target", "ret"): "Z3", ("vol_target", "sharpe"): "Z4"}
SAY = dict(ret="return", sharpe="Sharpe ratio")


def table(name, cost, key):
    """[blocks, markets] of one number."""
    v = {b: [] for b in B}
    for r in S:
        v[r["block"]].append(r[name][cost][key] if cost else r[name][key])
    return np.array([v[b] for b in B], float)


draw = np.random.default_rng(1).integers(0, len(B), (2000, len(B)))
out = dict(blocks=len(B), markets=N, tests={}, side={}, guard={}, power={})
print(f"{len(B)} blocks, {N} markets each")
for name in ("calibrated_quantile", "vol_target", "vol_regime_long"):
    print(f"{name}: {table(name, None, 'n').mean():.0f} trades a block")
    for cost in ("0", "10"):
        for s in ("ret", "sharpe"):
            p = table(name, cost, f"p_{s}")
            a = (p <= .05).mean(1)
            lo, hi = np.percentile(a[draw].mean(1), [2.5, 97.5])
            r = dict(share=float(a.mean()), lo=float(lo), hi=float(hi), at_1=float((p <= .0100).mean()), at_25=float((p <= .025).mean()), worst=float((p >= .95).mean()), mean_rank=float(100 * (1 - p.mean()) * 101 / 100), blocks_above=int((a > .05).sum()))
            r["verdict"] = "needs a repair" if r["share"] >= .075 and lo > .05 else "too strict" if hi < .05 else "no error of a size that matters"
            lab = TESTS.get((name, s), "") if cost == "0" else ""
            out["tests" if lab else "side"][f"{name}, {SAY[s]}, {cost} bps"] = dict(r, test=lab)
            print(f"  {lab or '--'} rank by {SAY[s]:12s} at {cost:>2s} bps: false alarms {r['share']:.1%} [{lo:.1%}, {hi:.1%}] (an honest comparison 5.0%); at 1%: {r['at_1']:.1%}, at 2.5%: {r['at_25']:.1%}; "
                  f"among the 5% worst: {r['worst']:.1%}; mean rank {r['mean_rank']:.1f}; above 5% in {r['blocks_above']} of {len(B)} blocks   {r['verdict'] if lab else ''}")
    rank5 = 100 * (1 - table(name, "0", "p_ret")) * 101 / 100
    g = np.random.default_rng(2)
    m = rank5[g.integers(0, len(B), (20000, 5)), g.integers(0, N, (20000, 5))].mean(1)
    out["guard"][name] = {str(c): float((m >= c).mean()) for c in (50, 60, 75, 80, 90)}
    print("  the guard-rail: mean rank by return over five blocks at least " + ", ".join(f"{c}: {v:.0%}" for c, v in out["guard"][name].items()) + " of the strategies without skill pass")
    # an edge of d basis points per trade: the project's comparison against the strategy's own results on the other random markets (5% each)
    ret, n, line = np.log1p(table(name, "0", "ret")), table(name, None, "n"), np.log1p(table(name, "0", "line_ret"))
    own = np.percentile(ret, 95, axis=1, keepdims=True)
    out["power"][name] = {str(d): [float((ret + n * d * 1e-4 > c).mean()) for c in (line, own)] for d in (0, .25, .5, 1, 2, 4)}
    print("  an edge per trade is noticed (random trades / the same trades on random markets): " + "; ".join(f"{d} bps {a:.0%} / {b:.0%}" for d, (a, b) in out["power"][name].items()))
json.dump(out, open(HERE / "out/report.json", "w"), indent=1)
