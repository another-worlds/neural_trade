"""planted_indicator_v1: what a formula that knows the answer, and learners that do not, reach on each planted market.

For every market (X20, X35: the xor combination 15 x 45; R10: RSI 45; N0: no signal), fold (-10..-2) and horizon
(10 / 15 / 20 bars), on the fold's exact OOS anchors (read from stored cells of the same timed layout), the scores of
- oracle: the planted score itself (no fitting);
- linear: a logistic on textbook RSIs and normalised price-to-EMA distances (5, 7, 9, 10, 14, 20, 21, 28, 30, 40, 55);
- right_product: the same plus the product of the two planted RSIs (X markets), or the planted RSI (R10, N0);
- products: the same plus every pairwise product of RSI 7 / 14 / 28 / 55;
- boosting: gradient boosting on the linear set's inputs.
Fitted on the training block only (43,200 bars), one fit per horizon, target = sign of the move beyond 5 bps.
Writes ref_scores/<market>_f<fold>.npz (scores per OOS anchor) and references.json (AUC per market, fold, horizon).
Run: python references.py <planted data dir> <dir of the reference cells' npz> [market ...]
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from calibrate_kappa import DEADBAND, TEXTBOOK_WIDE, TRAIN, ema, rsi_g

HERE = Path(__file__).resolve().parent
HORIZONS = (10, 15, 20)
FOLDS = tuple(range(-10, -1))
RULES = {"X20": (15, 45), "X35": (15, 45), "R10": (45,), "N0": (45,)}


def fold_anchors(cells_dir):
    """{fold: (first training anchor, OOS anchors)} from stored cells of the same layout (their `extra__anchor_bar`)."""
    out = {}
    for d in glob.glob(str(Path(cells_dir) / "*__f-*__s0-*")):
        f = int(re.search(r"__f(-\d+)__", d).group(1))
        p, m = Path(d) / "predictions_oos.npz", Path(d) / "meta.json"
        if f in out or not p.exists() or "train90" in d or "train60" in d:
            continue
        with np.load(p) as z:
            oos = z["extra__anchor_bar"].astype(int)
        blocks = json.load(open(m, encoding="utf-8"))["blocks"]
        out[f] = (blocks, oos)
    return out


def features(close):
    c = np.log(close)
    x = np.diff(c, prepend=c[0])
    cum = c - c[0]
    sig = np.sqrt(ema(x * x, 60)) + 1e-9
    F = np.column_stack([rsi_g(x, p) for p in TEXTBOOK_WIDE] +
                        [(cum - ema(cum, p)) / (sig * np.sqrt(p)) for p in TEXTBOOK_WIDE])
    R = [rsi_g(x, p) for p in (7, 14, 28, 55)]
    prod = np.column_stack([R[i] * R[j] for i in range(4) for j in range(i, 4)])
    return x, F, prod


def auc(y, s):
    m = np.abs(y) > DEADBAND
    return float(roc_auc_score(y[m] > 0, s[m]))


def main(data_dir, cells_dir, markets):
    anchors = fold_anchors(cells_dir)
    missing = [f for f in FOLDS if f not in anchors]
    print("folds with stored anchors:", sorted(anchors), "missing:", missing, flush=True)
    (HERE / "ref_scores").mkdir(exist_ok=True)
    out = {}
    for mk in markets:
        df = pd.read_csv(Path(data_dir) / f"{mk}.csv", usecols=["close"])
        w = np.load(Path(data_dir) / f"{mk}_oracle.npy")
        close = df["close"].to_numpy(float)
        lc = np.log(close)
        x, F, prod = features(close)
        per = RULES[mk]
        planted = rsi_g(x, per[0]) * rsi_g(x, per[1]) if len(per) == 2 else rsi_g(x, per[0])
        sets = {"linear": F, "right_product": np.column_stack([F, planted]), "products": np.column_stack([F, prod])}
        for f in sorted(anchors):
            blocks, oos = anchors[f]
            t_oos = oos                     # the decision bar: last_close = close[anchor] (checked on 9 stored cells)
            t0 = int(blocks["train"]["start"]) + 59          # sequence index + LOOKBACK - 1 = its decision bar
            assert int(blocks["train"]["n"]) == TRAIN
            tr = np.arange(t0, t0 + TRAIN)
            res, scores = {}, {"anchor": t_oos}
            for h in HORIZONS:
                ytr, yte = lc[tr + h] - lc[tr], lc[t_oos + h] - lc[t_oos]
                mtr = np.abs(ytr) > DEADBAND
                row = {"oracle": w[t_oos]}
                for name, Z in sets.items():
                    m, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-12
                    lr = LogisticRegression(C=0.1, max_iter=200).fit(((Z[tr] - m) / sd)[mtr], ytr[mtr] > 0)
                    row[name] = lr.decision_function((Z[t_oos] - m) / sd)
                gb = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=15,
                                                    min_samples_leaf=400, l2_regularization=5.0, random_state=0)
                gb.fit(F[tr][mtr], ytr[mtr] > 0)
                row["boosting"] = gb.decision_function(F[t_oos])
                for k, s in row.items():
                    res.setdefault(k, []).append(auc(yte, s))
                    scores[f"{k}__h{HORIZONS.index(h)}"] = np.asarray(s, np.float32)
                scores[f"y__h{HORIZONS.index(h)}"] = yte
            np.savez_compressed(HERE / "ref_scores" / f"{mk}_f{f}.npz", **scores)
            out.setdefault(mk, {})[str(f)] = res
        for k in ("oracle", "linear", "right_product", "products", "boosting"):
            a = np.array([out[mk][str(f)][k] for f in sorted(anchors)])
            print(f"{mk:4s} {k:14s} mean AUC h0..h2 {a.mean():.4f} (fold sd {a.mean(1).std(ddof=1):.4f}) | "
                  f"h0 {a[:, 0].mean():.4f} h1 {a[:, 1].mean():.4f} h2 {a[:, 2].mean():.4f}", flush=True)
        json.dump(out, open(HERE / "references.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or list(RULES))
