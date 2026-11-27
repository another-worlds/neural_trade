"""Recompute yearly means with 95% t-intervals over months from the tactical decay JSONs (read-only copies)."""
import json, math
import numpy as np
from scipy.stats import t as T

S = "D:/Разобрать/nt/acc_scratch/tactical-evidence/src/"


def tint(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float); n = len(v)
    if n < 2:
        return f"{v.mean():.4f} (n={n})" if n else "n/a"
    h = T.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return f"{v.mean():.4f} [{v.mean()-h:.4f},{v.mean()+h:.4f}] n={n}"


def table(fn, keys):
    rows = json.load(open(S + fn))
    print(f"== {fn}: months {rows[0]['month']}..{rows[-1]['month']} ({len(rows)})")
    years = sorted({r["month"][:4] for r in rows})
    for k in keys:
        print(" ", k)
        for y in years:
            print("   ", y, tint([r.get(k) for r in rows if r["month"][:4] == y]))
        v = [r.get(k) for r in rows]
        idx = np.arange(len(v)); vv = np.array([x if x is not None else np.nan for x in v], float); ok = np.isfinite(vv)
        print("    corr(month idx, %s) = %.3f" % (k, np.corrcoef(idx[ok], vv[ok])[0, 1]))


table("recut_lab_decay.json", ["auc", "top10_hit", "top10_bps"])
table("recut_lab_decay_nextopen.json", ["auc", "top10_hit", "top10_bps"])
table("lab_decay_vol.json", ["rv60", "har", "har_tb7"])
