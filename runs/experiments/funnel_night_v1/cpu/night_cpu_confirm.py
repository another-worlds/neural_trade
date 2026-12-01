"""funnel_night_v1, CPU branch, stage 3: confirm H1-H4 of SPEC_cpu_confirm.md on the 18 folds of sets A and B
(acc_recheck_binance's blocks shifted by 14,851 / 29,702 rows; the Binance file is a gap-free minute series).
Run with OMP_NUM_THREADS set (the GPU funnel runs next to it)."""
import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

import night_cpu_screens as ns

HERE = Path(__file__).resolve().parent
pr = (np.log(ns.H / ns.L)) ** 2 / (4 * np.log(2))
P = np.column_stack([np.log(ns.roll_mean(pr, k) + 1e-14) for k in (15, 60, 240, 1440)])
R = np.column_stack([P, ns.rng15, ns.rng60, ns.S1B[:, 8], ns.S1B[:, 4]])
noR = np.column_stack([ns.S1A[:, :48 + 7 + 3 + 2], np.delete(ns.S1B, [4, 8], axis=1)])
clip = lambda X: np.clip(np.nan_to_num(X, posinf=0, neginf=0), -50, 50)  # noqa: E731
R, noR = clip(R), clip(noR)
SHIFT = {"A": 14851, "B": 29702}
EXPECT = {"A": ["2025-10-27 16:46", "2025-11-27 15:19", "2025-12-28 13:52", "2026-01-28 12:25", "2026-02-28 10:58",
                "2026-03-31 09:31", "2026-05-01 08:04", "2026-06-01 06:37", "2026-07-02 05:10"],
          "B": ["2025-11-07 00:17", "2025-12-07 22:50", "2026-01-07 21:23", "2026-02-07 19:56", "2026-03-10 18:29",
                "2026-04-10 17:02", "2026-05-11 15:35", "2026-06-11 14:08", "2026-07-12 12:41"]}

folds = []
for set_name, sh in SHIFT.items():
    for i, fold in enumerate(ns.DEV):
        dd = [x for x in glob.glob(str(ns.CELLS / f"*control__f{fold}__s0*")) if (Path(x) / "meta.json").exists()][0]
        b = json.load(open(Path(dd) / "meta.json", encoding="utf-8"))["blocks"]
        start = b["train"]["start"] + sh
        assert str(ns.TS[start + ns.W])[:16] == EXPECT[set_name][i], (set_name, fold, ns.TS[start + ns.W])
        a_t = start + ns.W + np.arange(b["train"]["n"])
        a_o = b["test"]["start"] + sh + ns.W + np.arange(b["test"]["n"])
        assert a_o[-1] + ns.S < ns.N, "OOS block runs past the data"
        folds.append((f"{set_name}{fold}", a_t, a_o))

HYP = [("H1", "path_k1", "R", "base", 0.010), ("H2", "end_k1", "R", "base", 0.010), ("H3", "big20", "R", "base", 0.005),
       ("H4", "path_k1", "R+noR", "R", 0.005)]
rows = {}
for name, a_t, a_o in folds:
    for tn in ("path_k1", "end_k1", "big20"):
        T = ns.TARG[tn]
        yt, yo = T[a_t].astype(int), T[a_o]

        def score(X):
            return float(roc_auc_score(yo, ns.fit_lr(X[a_t], yt)(X[a_o])))
        rows.setdefault(tn, {})[name] = {"base": score(ns.HARX), "R": score(np.column_stack([ns.HARX, R])),
                                         "R+noR": score(np.column_stack([ns.HARX, R, noR]))}
        print(name, tn, {k: round(v, 4) for k, v in rows[tn][name].items()}, flush=True)

res = {}
for h, tn, a, b, me in HYP:
    dlt = np.array([rows[tn][f][a] - rows[tn][f][b] for f, _, _ in folds])
    m, sd, n = dlt.mean(), dlt.std(ddof=1), len(dlt)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    p = float(2 * stats.t.sf(abs(m / (sd / math.sqrt(n))), n - 1)) if sd > 0 else 0.0
    res[h] = {"target": tn, "comparison": f"{a} - {b}", "min_effect": me, "mean": float(m), "lo": float(m - half),
              "hi": float(m + half), "p": p, "positive_folds": int((dlt > 0).sum()), "n": n}
order = sorted(res, key=lambda h: res[h]["p"])
for i, h in enumerate(order):
    res[h]["p_holm"] = float(min(1.0, max((len(order) - j) * res[order[j]]["p"] for j in range(i + 1))))
    v = res[h]
    v["verdict"] = ("confirmed" if v["p_holm"] < 0.05 and v["mean"] >= v["min_effect"] else
                    "refuted" if v["hi"] < v["min_effect"] else "inconclusive")
json.dump({"folds": [f for f, _, _ in folds], "per_fold": rows, "hypotheses": res}, open(HERE / "summary_confirm.json", "w", encoding="utf-8"), indent=1)
lines = ["CPU confirmation on 18 untouched folds (sets A + B), logistic, h = 15"]
for tn, per in rows.items():
    lines.append(f"  {tn}: " + "  ".join(f"{g} {np.mean([per[f][g] for f in per]):.4f}" for g in ("base", "R", "R+noR")))
for h in ("H1", "H2", "H3", "H4"):
    v = res[h]
    lines.append(f"{h} {v['target']:8s} {v['comparison']:12s} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] "
                 f"folds>0 {v['positive_folds']}/{v['n']} Holm p {v['p_holm']:.4f} (min {v['min_effect']}) -> {v['verdict'].upper()}")
txt = "\n".join(lines)
(HERE / "result_confirm.txt").write_text(txt, encoding="utf-8")
print(txt)
print(pd.Timestamp.now())
