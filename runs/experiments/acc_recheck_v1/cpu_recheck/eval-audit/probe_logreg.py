"""Rebuild the capacity_v1 folds with the package's own plan, refit the logreg_lags baseline exactly as the scorer
does, verify its AUC against the stored reports, then measure where its skill comes from:
  A  as the scorer (features from the window ending at close[t], target close[t+h]-close[t], 5 bps mask)
  B  features lagged one bar (window ending at close[t-1]), same target
  C  same features, tradable target: entry at the next bar's open, open[t+1] -> close[t+h]
  D  same as A but unmasked (all non-zero moves)
Then the same A/B/C on real Binance BTC/USDT 1-minute bars (2025-10..2026-10), five 10-day-train / 10-day-OOS
folds with an 80-bar gap. Every AUC with its moving-block-bootstrap SE (block 80)."""
import json
import sys

import numpy as np
import pandas as pd
import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.data.processor import DataProcessor
from neural_trade.data.plan import make_plan
from neural_trade.evaluation.baselines import BaselineSet, lag_features
from neural_trade.metrics.direction_labels import direction_labels_np
from neural_trade.metrics.statistics import auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

L, H, DB = 60, (10, 15, 20), 5.0


def boot_se(lab, p, block=80, n_boot=200, seed=0):
    n = len(lab)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    v = []
    for _ in range(n_boot):
        st = rng.integers(0, n - block + 1, size=nb)
        idx = (st[:, None] + np.arange(block)).reshape(-1)[:n]
        v.append(auc_score(lab[idx], p[idx]))
    return float(np.nanstd(v, ddof=1))


def windows(close, anchors, shift=0):
    idx = (np.asarray(anchors)[:, None] - shift) + np.arange(-L, 0)[None, :]
    return close[idx]


def targets(close, opn, anchors, entry="close"):
    a = np.asarray(anchors)
    ref = close[a - 1] if entry == "close" else opn[a]
    y = np.stack([close[a - 1 + h] - ref for h in H], 1)
    return y, ref


def fit_eval(close, opn, tr, te):
    out = {}
    Xtr, Xte = windows(close, tr), windows(close, te)
    Xtr1, Xte1 = windows(close, tr, 1), windows(close, te, 1)
    for variant in ("A", "B", "C", "D"):
        entry = "open" if variant == "C" else "close"
        ytr, rtr = targets(close, opn, tr, entry)
        yte, rte = targets(close, opn, te, entry)
        Ftr = lag_features(Xtr1 if variant == "B" else Xtr)
        Fte = lag_features(Xte1 if variant == "B" else Xte)
        sc = StandardScaler().fit(Ftr)
        db = 0.0 if variant == "D" else DB
        ltr = direction_labels_np(ytr, rtr, db)
        lte = direction_labels_np(yte, rte, db)
        for i, h in enumerate(("h0", "h1", "h2")):
            lab, m = ltr[h]
            if variant == "D":
                m = m & (ytr[:, i] != 0)
            lr = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(Ftr)[m], lab[m])
            labt, mt = lte[h]
            if variant == "D":
                mt = mt & (yte[:, i] != 0)
            p = lr.predict_proba(sc.transform(Fte))[:, 1]
            out[f"{variant}_{h}"] = (auc_score(labt[mt], p[mt]), boot_se(labt[mt], p[mt]))
            if variant == "A" and h == "h1":
                out["coef_A_h1"] = dict(zip(["lag1", "lag5", "lag10", "lag15", "lag20", "lag30", "lag59", "vol"],
                                            np.round(lr.coef_[0], 4).tolist()))
    # cross-check with the package's BaselineSet exactly as scorer.score_result calls it
    bs = BaselineSet.fit(Xtr, targets(close, opn, tr)[0], close[np.asarray(tr) - 1], DB)
    yte, rte = targets(close, opn, te)
    Fte = bs.scaler.transform(lag_features(Xte))
    lte = direction_labels_np(yte, rte, DB)
    lab, m = lte["h1"]
    out["pkg_h1"] = auc_score(lab[m], bs.logreg["h1"].predict_proba(Fte)[:, 1][m])
    return out


def bitstamp():
    cfg = Config()
    for k, v in dict(CSV_PATH="D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv", N_FOLDS=100,
                     MAX_SEQUENCE_COUNT=1500000, VAL_FRACTION=0.02, CAL_FRACTION=0.02).items():
        setattr(cfg, k, v)
    df, close = DataProcessor(cfg).load_and_prepare_data()
    opn = df["Open"].to_numpy("float32")
    plan = make_plan(cfg, df)
    rep = {}
    for f in (-96, -95, -94, -93, -92):
        fold = plan.fold(f)
        tr, te = plan.anchors[fold.train], plan.anchors[fold.test]
        r = fit_eval(close.astype(float), opn.astype(float), tr, te)
        r["n_train"], r["n_test"] = len(tr), len(te)
        r["test_first"] = str(df["timestamp"].iloc[int(te[0]) - 1])
        rep[f] = r
        print("bitstamp", f, json.dumps(r, default=float), file=sys.stderr)
    return rep


def binance():
    df = pd.read_csv("D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv", parse_dates=["timestamp"])
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    close, opn = df["close"].to_numpy(float), df["open"].to_numpy(float)
    gaps = np.diff(df["timestamp"].values).astype("timedelta64[m]").astype(int)
    day = 1440
    rep = {}
    n = len(df)
    for k in range(5):
        start = L + k * 60 * day                     # folds 60 days apart
        tr = np.arange(start, start + 10 * day)
        te = np.arange(tr[-1] + 81, tr[-1] + 81 + 10 * day)
        if te[-1] + max(H) >= n:
            break
        r = fit_eval(close, opn, tr, te)
        r["test_first"] = str(df["timestamp"].iloc[int(te[0]) - 1])
        r["holes_in_span"] = int(np.sum(gaps[tr[0] - L:te[-1] + max(H)] != 1))
        rep[k] = r
        print("binance", k, json.dumps(r, default=float), file=sys.stderr)
    return rep


if __name__ == "__main__":
    out = {"bitstamp": bitstamp(), "binance": binance()}
    json.dump(out, open("logreg_probe.json", "w"), indent=1, default=float)
    for src, rep in out.items():
        print(f"== {src}")
        for key in [f"{v}_{h}" for v in "ABCD" for h in ("h0", "h1", "h2")]:
            vals = np.array([r[key][0] for r in rep.values()])
            ses = np.array([r[key][1] for r in rep.values()])
            print(f"{key}: mean AUC {vals.mean():.4f} se_folds {vals.std(ddof=1)/np.sqrt(len(vals)):.4f} "
                  f"mean per-fold boot se {ses.mean():.4f} | " + " ".join(f"{x:.4f}" for x in vals))
        if src == "bitstamp":
            print("pkg_h1 (BaselineSet as the scorer):", [round(r["pkg_h1"], 4) for r in rep.values()])
        print("coef_A_h1 fold0:", list(rep.values())[0]["coef_A_h1"])
