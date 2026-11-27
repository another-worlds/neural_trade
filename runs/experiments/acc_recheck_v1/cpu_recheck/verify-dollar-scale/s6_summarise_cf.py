import glob
import json

import numpy as np
from scipy import stats

LN2 = np.log(2.0)
rs = [json.load(open(f)) for f in sorted(glob.glob("D:/Разобрать/nt/acc_scratch/verify-dollar-scale/s3_counterfactual_f*.json"))]
rs.sort(key=lambda r: r["fold"])
for bn in ("cal", "test"):
    print(f"== {bn}: k (block h1 $ std / train h1 $ std) {[round(r[bn]['k'], 2) for r in rs]} folds {[r['fold'] for r in rs]}")
    print(f"   repro max|dP| h1 {[round(r[bn]['repro_maxdiff_prob_h1'], 3) for r in rs]}")
    for h in ("h0", "h1", "h2"):
        o = np.array([r[bn][f"orig_{h}_bce"] for r in rs])
        m = np.array([r[bn][f"matched_{h}_bce"] for r in rs])
        tm = stats.ttest_1samp(m - LN2, 0.0)
        td = stats.ttest_rel(m, o)
        eo = np.array([r[bn][f"orig_{h}_Er2_Ev"] for r in rs])
        em = np.array([r[bn][f"matched_{h}_Er2_Ev"] for r in rs])
        lo = np.array([r[bn][f"orig_{h}_mean_abs_logit"] for r in rs])
        lm = np.array([r[bn][f"matched_{h}_mean_abs_logit"] for r in rs])
        print(f"   {h}: BCE orig {np.round(o, 4)} matched {np.round(m, 4)} | matched-ln2 mean {np.mean(m - LN2):+.4f} "
              f"t={tm.statistic:.2f} p={tm.pvalue:.4f} | matched-orig mean {np.mean(m - o):+.4f} t={td.statistic:.2f} "
              f"p={td.pvalue:.4f}")
        print(f"       |logit| orig {np.round(lo, 3)} matched {np.round(lm, 3)} | E[r2]/E[v] orig {np.round(eo, 2)} "
              f"matched {np.round(em, 2)} (geo-mean {np.exp(np.log(eo).mean()):.2f} -> {np.exp(np.log(em).mean()):.2f})")
    print("   h1 per-fold matched-orig (day SE):",
          [(round(r[bn]["h1_bce_matched_minus_orig_mean"], 4), round(r[bn]["h1_bce_matched_minus_orig_day_se"], 4)) for r in rs])
