"""funnel_night_v1, stage 1 addendum (exploratory, written after night_cpu_screens.py showed +0.024..+0.036 AUC on
path_k1): is the gain the high-low range that the close-only HAR lacks, or do the indicators' shapes add beyond a
range-aware anchor? Same folds, targets and logistic model as night_cpu_screens.py (whose feature code this imports
without re-running its screen: it is executed with __name__ guarded by a flag).

Groups (each added to the HAR base unless stated):
  P        Parkinson HAR: log mean of ln(H/L)^2 / (4 ln 2) over 15 / 60 / 240 / 1440 bars
  R        P + the 15/60-bar range relative to sigma + ATR14 / sigma + Bollinger bandwidth (range size)
  noR      the indicators and keys WITHOUT the range-size features (shape and position only)
  R+noR    everything; and noR measured over a new base HAR + R ("does shape add beyond a range-aware anchor?")
Rule as stage 1 (>= +0.005 and the interval above 0); tries recorded; logistic only.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


import night_cpu_screens as ns  # noqa: E402  (builds the features; its screen is skipped by the flag)

HERE = Path(__file__).resolve().parent
pr = (np.log(ns.H / ns.L)) ** 2 / (4 * np.log(2))
P = np.column_stack([np.log(ns.roll_mean(pr, k) + 1e-14) for k in (15, 60, 240, 1440)])
R = np.column_stack([P, ns.rng15, ns.rng60, ns.S1B[:, 8], ns.S1B[:, 4]])      # + range15/60, ATR/sigma, bandwidth
keys_noR = ns.S1A[:, :48 + 7 + 3 + 2]                                          # hour x weekend, dow, |stretch|, regime
ind_noR = np.delete(ns.S1B, [4, 8], axis=1)                                     # drop bandwidth and ATR
noR = np.column_stack([keys_noR, ind_noR])
clip = lambda X: np.clip(np.nan_to_num(X, posinf=0, neginf=0), -50, 50)  # noqa: E731
P, R, noR = clip(P), clip(R), clip(noR)

rows = {}
for fold in ns.DEV:
    a_t, a_o = ns.fold_anchors(fold)
    for tn, T in ns.TARG.items():
        m_t, m_o = ns.MASK.get(tn, np.ones(ns.N, bool))[a_t], ns.MASK.get(tn, np.ones(ns.N, bool))[a_o]
        base = np.column_stack([ns.HARX, ns.CONTR]) if tn == "direction" else ns.HARX
        yt, yo = T[a_t][m_t].astype(int), T[a_o][m_o]

        def score(X):
            return float(roc_auc_score(yo, ns.fit_lr(X[a_t][m_t], yt)(X[a_o][m_o])))
        r = {"base": score(base), "P": score(np.column_stack([base, P])), "R": score(np.column_stack([base, R])),
             "noR": score(np.column_stack([base, noR])), "R+noR": score(np.column_stack([base, R, noR]))}
        rows.setdefault(tn, {})[fold] = r
        print(fold, tn, {k: round(v, 4) for k, v in r.items()}, flush=True)


def paired(per, a, b):
    dlt = np.array([per[f][a] - per[f][b] for f in ns.DEV])
    m, sd, n = dlt.mean(), dlt.std(ddof=1), len(dlt)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    p = float(2 * stats.t.sf(abs(m / (sd / math.sqrt(n))), n - 1)) if sd > 0 else 0.0
    return {"mean": float(m), "lo": float(m - half), "hi": float(m + half), "p": p, "positive_folds": int((dlt > 0).sum()),
            "pass": bool(m >= 0.005 and m - half > 0)}


COMP = [("P", "base"), ("R", "base"), ("noR", "base"), ("R+noR", "base"), ("R+noR", "R")]
res = {tn: {f"{a} - {b}": paired(per, a, b) for a, b in COMP} for tn, per in rows.items()}
k = sum(len(v) for v in res.values())
lines = [f"stage 1 addendum (exploratory): {k} comparisons, logistic, h = 15, 9 dev folds"]
for tn, per in rows.items():
    lines.append(f"\n{tn}: base {np.mean([per[f]['base'] for f in ns.DEV]):.4f}  "
                 + "  ".join(f"{g} {np.mean([per[f][g] for f in ns.DEV]):.4f}" for g in ("P", "R", "noR", "R+noR")))
    for c, v in res[tn].items():
        lines.append(f"  {c:12s} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] folds>0 {v['positive_folds']}/9 "
                     f"p {v['p']:.3f} {'PASS' if v['pass'] else '-'}")
json.dump({"per_fold": rows, "paired": res, "tries": k}, open(HERE / "summary_attribution.json", "w", encoding="utf-8"), indent=1)
txt = "\n".join(lines)
(HERE / "result_attribution.txt").write_text(txt, encoding="utf-8")
print(txt)
