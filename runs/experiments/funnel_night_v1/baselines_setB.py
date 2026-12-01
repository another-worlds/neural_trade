"""funnel_night_v1, CPU, exploratory (no verdict): the confirmed `hygiene` arm and `control` against price-only
baselines on the same set-B OOS bars (folds -10..-6), fitted on each fold's training block only, as in acc_recheck_v1
part B (analyze_binance.py, imported: it loads the Binance file and the features).
- Size (h1): Spearman of the baseline sigma with |y_h1|. HAR = least squares of log(y^2 + 1) on log RV 15/60/240/1440
  and hour dummies, with a smearing correction (acc_recheck_v1's sp_har_absmove); HAR+P adds the Parkinson
  high-low terms over the same windows (the range-aware anchor of the CPU branch).
- Direction: masked (5 bps) AUC, mean over h0-h2: the 13-feature logistic (auc_lr13) and the scorer's stored
  logreg_lags baseline.
Network values are the 3-seed means of cells_stage3.json.
Run: CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=4 PYTHONPATH=<checkout>/src python baselines_setB.py"""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "acc_recheck_v1"))
import analyze_binance as ab  # noqa: E402

STORE = ab.MAIN / "runs/scenarios/funnel_night_v1_confirm"
FOLDS = [-10, -9, -8, -7, -6]
SEEDS = [0, 1, 2]
CELLS = json.load(open(HERE / "cells_stage3.json"))
pr = (np.log(ab.Hh / ab.Ll)) ** 2 / (4 * np.log(2))
PK = np.stack([np.log(ab.roll_mean(pr, k) + 1e-14) for k in (15, 60, 240, 1440)], 1)


def cell_dir(arm, fold, seed):
    d = [x for x in glob.glob(str(STORE / f"*-{arm}__f{fold}__s{seed}-*")) if (Path(x) / "result.json").exists()]
    assert len(d) == 1, (arm, fold, seed, d)
    return Path(d[0])


def har_sigma(X_t, y_t, X_o):
    ok = np.all(np.isfinite(X_t), 1)
    ly = np.log(y_t ** 2 + 1.0)
    coef, *_ = np.linalg.lstsq(X_t[ok], ly[ok], rcond=None)
    smear = float(np.mean(np.exp(ly[ok] - X_t[ok] @ coef)))
    return np.sqrt(np.exp(np.nan_to_num(X_o) @ coef) * smear)


def net(arm, fold, key):
    return float(np.mean([CELLS[f"{arm}|{fold}|{s}"][key] for s in SEEDS]))


rows = {}
for fold in FOLDS:
    d = cell_dir("control", fold, 0)
    b = json.load(open(d / "meta.json"))["blocks"]
    S = json.load(open(d / "result.json"))["scores"]
    f, _, xo = ab.load_block(d / "predictions_oos.npz")
    a_o = np.asarray(xo["anchor_bar"], int)
    _, _, xoh = ab.load_block(cell_dir("hygiene", fold, 0) / "predictions_oos.npz")
    assert np.array_equal(a_o, np.asarray(xoh["anchor_bar"], int)), "arms scored different bars"
    a_t = ab.anchors(b["train"])
    steps = [int(x) for x in f.horizon_steps]
    lab_o = ab.direction_labels_np(f.y, f.last_close, ab.DB)
    close_tr = ab.C[a_t]
    y_tr = np.stack([ab.C[a_t + s] - close_tr for s in steps], 1)
    lab_t = ab.direction_labels_np(y_tr, close_tr, ab.DB)
    F_t, F_o = ab.F13[a_t], ab.F13[a_o]
    fin = np.all(np.isfinite(F_t), 1)
    sc = StandardScaler().fit(F_t[fin])
    lr13, lags = [], []
    for i, h in enumerate(ab.H):
        lab, m = lab_o[h]
        labt, mt = lab_t[h]
        ok = fin & mt
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(F_t[ok]), labt[ok])
        p = lr.predict_proba(np.nan_to_num(sc.transform(np.nan_to_num(F_o))))[:, 1]
        lr13.append(ab.auc(lab[m], p[m]))
        lags.append(S[f"baseline/logreg_lags/{h}/direction/auc"])
    y1 = f.y[:, 1]
    Hd_t, Hd_o = ab.har_design(a_t), ab.har_design(a_o)
    sg_har = har_sigma(Hd_t, y_tr[:, 1], Hd_o)
    sg_harp = har_sigma(np.concatenate([Hd_t, PK[a_t]], 1), y_tr[:, 1], np.concatenate([Hd_o, PK[a_o]], 1))
    rows[fold] = {"oos": [str(ab.TS[a_o[0]]), str(ab.TS[a_o[-1]])], "n_oos": int(len(a_o)),
                  "dir_control": net("control", fold, "dir"), "dir_hygiene": net("hygiene", fold, "dir"),
                  "dir_lr13": float(np.mean(lr13)), "dir_logreg_lags": float(np.mean(lags)),
                  "size_control": net("control", fold, "size"), "size_hygiene": net("hygiene", fold, "size"),
                  "size_har": ab.sp(sg_har, np.abs(y1)), "size_har_p": ab.sp(sg_harp, np.abs(y1))}
    print(fold, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[fold].items()}, flush=True)


def tci(d):
    d = np.asarray(d, float)
    m, sd, n = d.mean(), d.std(ddof=1), len(d)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return {"mean": float(m), "lo": float(m - half), "hi": float(m + half), "positive": int((d > 0).sum()), "n": n}


PAIRS = [("size_hygiene", "size_har"), ("size_hygiene", "size_har_p"), ("size_control", "size_har"),
         ("size_control", "size_har_p"), ("dir_hygiene", "dir_lr13"), ("dir_hygiene", "dir_logreg_lags"),
         ("dir_control", "dir_lr13"), ("dir_control", "dir_logreg_lags")]
paired = {f"{a} - {b}": tci([rows[f][a] - rows[f][b] for f in FOLDS]) for a, b in PAIRS}
means = {k: float(np.mean([rows[f][k] for f in FOLDS])) for k in rows[FOLDS[0]] if k not in ("oos", "n_oos")}
json.dump({"folds": FOLDS, "rows": rows, "means": means, "paired": paired}, open(HERE / "baselines_setB.json", "w"),
          indent=1)
L = ["Set B (folds -10..-6), exploratory: network 3-seed means against price-only baselines on the same OOS bars",
     "means: " + "  ".join(f"{k} {v:.4f}" for k, v in means.items()), ""]
for k, v in paired.items():
    L.append(f"{k:34s} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]  folds>0 {v['positive']}/{v['n']}")
(HERE / "baselines_setB.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
