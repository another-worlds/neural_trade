"""Re-judge funnel_night_v1 stage 3 (GPU) and the CPU confirmation under the NT-032 rule (lower CI bound >= minimum
effect), with Holm step-down over each family: the hypothesis with the k-th smallest p is judged on a two-sided
interval at level 1 - alpha / (m - k + 1), until the first one fails. p here tests the minimum-effect null
(delta <= min effect, one-sided, reported two-sided so it matches the interval).
Writes rejudge_nt032.txt (stdout) and rejudge_nt032.json (read by docs/presentation/night_funnel/build.py)."""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent


def judge(family, alpha=0.05):
    rows, out = [], {}
    for name, d, me in family:
        d = np.asarray(d, float)
        n, m, sd = len(d), d.mean(), d.std(ddof=1)
        se = sd / math.sqrt(n)
        p_me = 2 * stats.t.sf((m - me) / se, n - 1) if m > me else 1.0
        rows.append([name, d, me, m, se, n, p_me])
    rows.sort(key=lambda r: r[6])
    k_total, alive = len(rows), True
    for k, (name, d, me, m, se, n, p_me) in enumerate(rows):
        a_k = alpha / (k_total - k)
        t = stats.t.ppf(1 - a_k / 2, n - 1)
        lo, hi = m - t * se, m + t * se
        lo95 = m - stats.t.ppf(0.975, n - 1) * se
        hi95 = m + stats.t.ppf(0.975, n - 1) * se
        if alive and lo >= me:
            v = "confirmed"
        else:
            alive = False
            v = "refuted" if hi95 < me else "inconclusive"
        print(f"{name:22s} mean {m:+.4f}  95% [{lo95:+.4f}, {hi95:+.4f}]  Holm level {1 - a_k:.4f}: "
              f"[{lo:+.4f}, {hi:+.4f}]  min {me}  p(min-effect null) {p_me:.4f}  -> "
              f"{'beats (confirmed)' if v == 'confirmed' else v}")
        out[name.split()[0]] = {"mean": float(m), "lo95": float(lo95), "hi95": float(hi95), "level": float(1 - a_k),
                                "lo": float(lo), "hi": float(hi), "min": me, "p_min_null": float(p_me), "n": n,
                                "verdict": v}
    return out


s3 = json.load(open(ROOT / "result_stage3.json"))["hygiene"]
print("GPU stage 3 (hygiene - control, 5 folds, 3-seed means):")
gpu = judge([("direction", s3["dir"]["diffs"], 0.010), ("size", s3["size"]["diffs"], 0.020)])

c = json.load(open(ROOT / "cpu/summary_confirm.json"))
pf, folds = c["per_fold"], c["folds"]
fam = []
for h, tn, a, b, me in [("H1 path_k1 R-base", "path_k1", "R", "base", 0.010), ("H2 end_k1 R-base", "end_k1", "R", "base", 0.010),
                        ("H3 big20 R-base", "big20", "R", "base", 0.005), ("H4 path_k1 noR|R", "path_k1", "R+noR", "R", 0.005)]:
    fam.append((h, [pf[tn][f][a] - pf[tn][f][b] for f in folds], me))
print("\nCPU confirmation (18 folds) under the NT-032 rule:")
cpu = judge(fam)
json.dump({"rule": "NT-032: confirmed iff the Holm-level two-sided t interval's lower bound >= the minimum effect",
           "gpu": gpu, "cpu": cpu}, open(ROOT / "rejudge_nt032.json", "w", encoding="utf-8"), indent=1)
