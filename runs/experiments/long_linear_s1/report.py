"""Tables of long_linear_s1: python report.py out/<file>.json ..."""
import json
import math
import sys

import numpy as np
from scipy.stats import t as student

H = (10, 15, 20, 60, 240)
R = {}
for f in sys.argv[1:]:
    for m, r in json.load(open(f, encoding="utf-8")).items():
        R.setdefault(m, {}).update(r)
M = sorted(R)
keys = sorted({k for m in M for k in R[m] if "_" in k and isinstance(R[m][k], dict)}, key=lambda k: (k.split("_")[0], int(k.split("_")[1])))


def ci(d):
    d = d[np.isfinite(d)]
    hw = student.ppf(.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
    return f"{d.mean():+.4f} [{d.mean() - hw:+.4f}, {d.mean() + hw:+.4f}] >0 {(d > 0).mean():.0%} of {len(d)}"


def col(k, j=None):
    return np.array([np.mean(R[m][k]["auc"][:3]) if j is None else R[m][k]["auc"][j] for m in M if k in R[m]]), [m for m in M if k in R[m]]


print("model_days    months  AUC 10-20 min   by horizon " + " ".join(f"{h:>7d}" for h in H) + "   gross bps of the top 5% at each horizon")
for k in keys:
    v, ms = col(k)
    print(f"{k:12s} {len(v):4d}   {v.mean():.4f}           " + " ".join(f"{col(k, j)[0].mean():7.4f}" for j in range(5)) + "   "
          + " ".join(f"{np.mean([R[m][k]['gross'][j][1] for m in ms]):+6.2f}" for j in range(5)))


def nw(d, lags=12):
    """The 95% interval with Newey-West errors: neighbouring months share most of a long training block."""
    e = d - d.mean()
    v = (e @ e + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) for k in range(1, lags + 1))) / len(d)
    hw = student.ppf(.975, len(d) - 1) * math.sqrt(v / len(d))
    return f"{d.mean():+.4f} [{d.mean() - hw:+.4f}, {d.mean() + hw:+.4f}]  lag-1 correlation {e[1:] @ e[:-1] / (e @ e):+.2f}"


print("\nthe main pairs with Newey-West errors (12 months), and the years with a positive mean:")
for a, b in (("price_8", "ret_8"), ("price_30", "ret_30"), ("price_365", "ret_365"), ("ind_30", "price_30"), ("price_90", "price_30"), ("price_365", "price_90"), ("price_1095", "price_365")):
    ms = [m for m in M if a in R[m] and b in R[m]]
    d = np.array([np.mean(R[m][a]["auc"][:3]) - np.mean(R[m][b]["auc"][:3]) for m in ms])
    ys = sorted({m[:4] for m in ms})
    print(f"  {a:10s} - {b:10s} {nw(d)}  years above zero {sum(d[[m[:4] == y for m in ms]].mean() > 0 for y in ys)}/{len(ys)}")
print("\npaired by month, AUC 10-20 min:")
for a, b in [(a, b) for a in keys for b in keys if a != b and a.split("_")[1] == b.split("_")[1] and b.startswith("ret")] + \
        [(a, b) for a in keys for b in keys if a.split("_")[0] == b.split("_")[0] and int(a.split("_")[1]) > int(b.split("_")[1])]:
    ms = [m for m in M if a in R[m] and b in R[m]]
    print(f"  {a:10s} - {b:10s} " + ci(np.array([np.mean(R[m][a]["auc"][:3]) - np.mean(R[m][b]["auc"][:3]) for m in ms])))
print("\nby year (AUC 10-20 min):")
for y in sorted({m[:4] for m in M}):
    print(f"  {y} " + "  ".join(f"{k} {np.mean([np.mean(R[m][k]['auc'][:3]) for m in M if m.startswith(y) and k in R[m]]):.4f}" for k in keys if any(m.startswith(y) and k in R[m] for m in M)))
print("\ngross bps of the most confident 5% of bars, mean of 10 to 20 minutes, by year:")
for k in ("price_90", "price_30", "ret_30"):
    print(f"  {k:10s} " + "  ".join(f"{y} {np.mean([np.mean([R[m][k]['gross'][j][1] for j in range(3)]) for m in M if m.startswith(y)]):+.1f}" for y in sorted({m[:4] for m in M})))
