"""NT-321 (1), exploratory addendum (not pre-registered; added after the logistic screen came back negative): does a
non-linear learner (sklearn HistGradientBoosting) find what the logistic screen did not? Same blocks, targets and
feature groups as bank_screen.py (imported from it); 4 targets x 3 groups = 12 more comparisons, reported with the
count. CPU, minutes."""
import math

import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier

import bank_screen as bs  # noqa: E402  (runs the feature build; the logistic results are re-written, unchanged)

GROUPS = ["SW", "LW", "LC"]


def fit_gbm(X, y):
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                       l2_regularization=1.0, early_stopping=False, random_state=0).fit(X, y)
    return lambda Z: m.predict_proba(Z)[:, 1]


rows = {}
for fold in bs.DEV:
    import glob
    import json
    from pathlib import Path
    d = [x for x in glob.glob(str(bs.CELLS / f"*control__f{fold}__s0*")) if (Path(x) / "meta.json").exists()][0]
    b = json.load(open(Path(d) / "meta.json", encoding="utf-8"))["blocks"]
    a_t = b["train"]["start"] + bs.W + np.arange(b["train"]["n"])
    a_o = b["test"]["start"] + bs.W + np.arange(b["test"]["n"])
    for tn, T in bs.TARG.items():
        m_t = bs.MASK.get(tn, np.ones(bs.N, bool))[a_t]
        m_o = bs.MASK.get(tn, np.ones(bs.N, bool))[a_o]
        base = np.column_stack([bs.HARX, bs.CONTR]) if tn == "direction" else bs.HARX
        yt, yo = T[a_t][m_t].astype(int), T[a_o][m_o]
        r = {"base": bs.auc(yo, fit_gbm(base[a_t][m_t], yt)(base[a_o][m_o]))}
        for g in GROUPS:
            X = np.column_stack([base, bs.feat[g]])
            r[g] = bs.auc(yo, fit_gbm(X[a_t][m_t], yt)(X[a_o][m_o]))
        rows.setdefault(tn, {})[fold] = r
        print("gbm", fold, tn, {k: round(v, 4) for k, v in r.items()}, flush=True)

lines = ["exploratory GBM addendum (12 comparisons; not pre-registered)"]
out = {}
for tn, per in rows.items():
    out[tn] = {"base_mean": float(np.mean([per[f]["base"] for f in bs.DEV]))}
    lines.append(f"\n{tn}: GBM base AUC {out[tn]['base_mean']:.4f} (logistic base {np.mean([bs.rows[tn][f]['base'] for f in bs.DEV]):.4f})")
    for g in GROUPS:
        dlt = np.array([per[f][g] - per[f]["base"] for f in bs.DEV])
        m, sd, n = dlt.mean(), dlt.std(ddof=1), len(dlt)
        half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
        out[tn][g] = {"mean": float(m), "lo": float(m - half), "hi": float(m + half), "positive_folds": int((dlt > 0).sum())}
        lines.append(f"  +{g:3s} {m:+.4f} [{m - half:+.4f}, {m + half:+.4f}] folds>0 {(dlt > 0).sum()}/9")
json.dump({"per_fold": rows, "paired": out}, open(bs.HERE / "summary_gbm.json", "w", encoding="utf-8"), indent=1)
txt = "\n".join(lines)
(bs.HERE / "result_gbm.txt").write_text(txt, encoding="utf-8")
print(txt)
