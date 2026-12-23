"""planted_indicator_v1, CPU step 2: the COMBINATION market (rule "xor": fast RSI x slow RSI), how strong it is, who sees it.

For each (fast, slow, kappa), on the 9 dev folds of the Binance timed layout, the h1 (15-bar) direction AUC on the OOS
block, 5 bps deadband, of
- the ORACLE: the planted product;
- "linear": a logistic on the wide textbook set (it should see nothing);
- "right_product": the same set plus the product of the two planted RSIs (a person who guessed the combination);
- "products": the set plus all pairwise products of the RSIs at 7 / 14 / 28 / 55 (a person who tries textbook pairs);
- "boosting": a generic non-linear learner on the textbook set, trained on 30 days, and on 90 days where the file allows.
Run: python calibrate_combo.py <binance csv> <out json> <fast> <slow> <kappa> [<kappa> ...]
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from calibrate_kappa import CAL, DEADBAND, GAP, H, OOS, STARTS, TEXTBOOK_WIDE, TRAIN, VAL, ema, rsi_g
from planted_market import simulate_signs, xor_centre


def main(src, out, fast, slow, kappas):
    df = pd.read_csv(src)
    ts = pd.to_datetime(df["timestamp"])
    c = np.log(df["close"].to_numpy(float))
    r = np.diff(c, prepend=c[0])
    pos = [int(np.searchsorted(ts.to_numpy(), np.datetime64(s))) for s in STARTS]
    u = np.random.default_rng(100).random(len(r))
    rows = []
    for kappa in kappas:
        cen = xor_centre(np.abs(r), (fast, slow), kappa, u)
        s, w = simulate_signs(np.abs(r), "xor", (fast, slow), kappa, u, cen)
        x = s * np.abs(r)
        cum = np.cumsum(x)
        fut = np.full(len(x), np.nan)
        fut[:-H] = cum[H:] - cum[:-H]
        sig = np.sqrt(ema(x * x, 60)) + 1e-9
        F = np.column_stack([rsi_g(x, p) for p in TEXTBOOK_WIDE] +
                            [(cum - ema(cum, p)) / (sig * np.sqrt(p)) for p in TEXTBOOK_WIDE])
        FP = np.column_stack([F, rsi_g(x, fast) * rsi_g(x, slow)])
        R = [rsi_g(x, p) for p in (7, 14, 28, 55)]
        FA = np.column_stack([F] + [R[i] * R[j] for i in range(4) for j in range(i, 4)])
        res = {k: [] for k in ("oracle", "linear", "right_product", "products", "boosting", "boosting_90d")}
        for a0 in pos:
            a = a0 + 60
            b = a + TRAIN + GAP + VAL + GAP + CAL + GAP
            tr, te = np.arange(a, a + TRAIN), np.arange(b, b + OOS)
            ytr, yte = fut[tr], fut[te]
            mtr, mte = np.abs(ytr) > DEADBAND, np.abs(yte) > DEADBAND
            res["oracle"].append(roc_auc_score(yte[mte] > 0, np.sign(kappa) * w[te][mte]))
            for name, Z in (("linear", F), ("right_product", FP), ("products", FA)):
                m, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-12
                lr = LogisticRegression(C=0.1, max_iter=200).fit(((Z[tr] - m) / sd)[mtr], ytr[mtr] > 0)
                res[name].append(roc_auc_score(yte[mte] > 0, lr.decision_function(((Z[te] - m) / sd)[mte])))
            for name, back in (("boosting", 0), ("boosting_90d", 86400)):
                if a - back < 60:
                    continue
                t2 = np.arange(a - back, a + TRAIN)
                y2 = fut[t2]
                m2 = np.abs(y2) > DEADBAND
                gb = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=15,
                                                    min_samples_leaf=400, l2_regularization=5.0, random_state=0)
                gb.fit(F[t2][m2], y2[m2] > 0)
                res[name].append(roc_auc_score(yte[mte] > 0, gb.predict_proba(F[te][mte])[:, 1]))
        row = dict(fast=fast, slow=slow, kappa=kappa, centre=cen, share_up=float((x > 0).sum() / (x != 0).sum()),
                   **{k: float(np.mean(v)) for k, v in res.items()},
                   **{k + "_sd": float(np.std(v, ddof=1)) for k, v in res.items()}, folds=res)
        rows.append(row)
        print(f"xor {fast}x{slow} kappa={kappa:+.2f} up {row['share_up']:.3f} | " +
              " | ".join(f"{k} {row[k]:.4f} (sd {row[k + '_sd']:.3f}, n {len(res[k])})" for k in res), flush=True)
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), [float(k) for k in sys.argv[5:]])
