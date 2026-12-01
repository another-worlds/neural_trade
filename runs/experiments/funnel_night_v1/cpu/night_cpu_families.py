"""funnel_night_v1, CPU branch, exploratory (after the confirmation): which indicator families and keys carry H4's
+0.011 AUC on path_k1 beyond the range-aware anchor? On the 9 acc_recheck_v1 dev folds (stage 1's folds; the
confirmation folds A and B are not touched again). For each group: AUC of [HAR, R, group] minus [HAR, R] ("alone"),
and [HAR, R, noR] minus [HAR, R, noR without the group] ("drop"). Logistic, h = 15. Also k = 2 barriers and the
h = 10 / 20 horizons for the full noR block, to see how far the finding reaches."""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

import night_cpu_screens as ns

HERE = Path(__file__).resolve().parent
pr = (np.log(ns.H / ns.L)) ** 2 / (4 * np.log(2))
P = np.column_stack([np.log(ns.roll_mean(pr, k) + 1e-14) for k in (15, 60, 240, 1440)])
clip = lambda X: np.clip(np.nan_to_num(X, posinf=0, neginf=0), -50, 50)  # noqa: E731
R = clip(np.column_stack([P, ns.rng15, ns.rng60, ns.S1B[:, 8], ns.S1B[:, 4]]))
B = ns.S1B
GROUPS = {"hour x weekend": ns.S1A[:, 0:48], "day of week": ns.S1A[:, 48:55], "|stretch|": ns.S1A[:, 55:58],
          "RV regime": ns.S1A[:, 58:60], "RSI": B[:, [0]], "MACD": B[:, [1, 2]], "Bollinger %b": B[:, [3]],
          "Stochastic": B[:, [5, 6]], "Williams %R": B[:, [7]], "ADX/DI": B[:, [9, 10]], "CCI": B[:, [11]],
          "MFI": B[:, [12]], "OBV slope": B[:, [13]], "Donchian": B[:, [14]], "Keltner": B[:, [15]],
          "VWAP dist": B[:, [16]], "EMA dist": B[:, [17, 18, 19]]}
GROUPS = {k: clip(v) for k, v in GROUPS.items()}
NOR = np.column_stack(list(GROUPS.values()))


def tci(d):
    d = np.asarray(d)
    m, sd = d.mean(), d.std(ddof=1)
    half = stats.t.ppf(0.975, len(d) - 1) * sd / math.sqrt(len(d))
    return {"mean": float(m), "lo": float(m - half), "hi": float(m + half), "positive": int((d > 0).sum())}


folds = [ns.fold_anchors(f) for f in ns.DEV]
T = ns.TARG["path_k1"]
alone, drop = {g: [] for g in GROUPS}, {g: [] for g in GROUPS}
for a_t, a_o in folds:
    yt, yo = T[a_t].astype(int), T[a_o]

    def sc(X):
        return float(roc_auc_score(yo, ns.fit_lr(X[a_t], yt)(X[a_o])))
    base_r, full = sc(np.column_stack([ns.HARX, R])), sc(np.column_stack([ns.HARX, R, NOR]))
    for i, (g, F) in enumerate(GROUPS.items()):
        alone[g].append(sc(np.column_stack([ns.HARX, R, F])) - base_r)
        rest = np.column_stack([v for j, v in enumerate(GROUPS.values()) if j != i])
        drop[g].append(full - sc(np.column_stack([ns.HARX, R, rest])))
    print("fold done", flush=True)

# reach: k = 2 barriers and other horizons for the whole noR block over R
reach = {}
for S in (10, 15, 20):
    rend = np.full(ns.N, np.nan)
    rend[:-S] = ns.C[S:] / ns.C[:-S] - 1.0
    fh, fl = np.full(ns.N, np.nan), np.full(ns.N, np.nan)
    fh[:-S], fl[:-S] = ns.roll(ns.H, S, "max")[S:], ns.roll(ns.L, S, "min")[S:]
    exc = np.maximum(fh / ns.C - 1.0, 1.0 - fl / ns.C)
    for k in (1, 2):
        Tk = exc > k * ns.SIG * math.sqrt(S)
        d = []
        for a_t, a_o in folds:
            yt, yo = Tk[a_t].astype(int), Tk[a_o]
            r_ = float(roc_auc_score(yo, ns.fit_lr(np.column_stack([ns.HARX, R])[a_t], yt)(np.column_stack([ns.HARX, R])[a_o])))
            f_ = float(roc_auc_score(yo, ns.fit_lr(np.column_stack([ns.HARX, R, NOR])[a_t], yt)(np.column_stack([ns.HARX, R, NOR])[a_o])))
            d.append(f_ - r_)
        reach[f"path k{k} h{S}"] = tci(d)
        print("reach", S, k, reach[f"path k{k} h{S}"], flush=True)

out = {"alone": {g: tci(v) for g, v in alone.items()}, "drop": {g: tci(v) for g, v in drop.items()}, "reach": reach}
json.dump(out, open(HERE / "summary_families.json", "w", encoding="utf-8"), indent=1)
lines = ["exploratory: per-group contribution to path_k1 beyond [HAR, R] (9 dev folds, logistic)",
         f"{'group':16s} {'alone':>28s} {'drop from full':>30s}"]
for g in sorted(GROUPS, key=lambda g: -out["alone"][g]["mean"]):
    a, dr = out["alone"][g], out["drop"][g]
    lines.append(f"{g:16s} {a['mean']:+.4f} [{a['lo']:+.4f},{a['hi']:+.4f}] {a['positive']}/9   "
                 f"{dr['mean']:+.4f} [{dr['lo']:+.4f},{dr['hi']:+.4f}] {dr['positive']}/9")
lines.append("\nreach of the whole noR block over [HAR, R]:")
for k_, v in reach.items():
    lines.append(f"  {k_:12s} {v['mean']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] {v['positive']}/9")
txt = "\n".join(lines)
(HERE / "result_families.txt").write_text(txt, encoding="utf-8")
print(txt)
