"""NT-320 criterion 2: the unsigned baseline's AUC against acc_recheck_v1's ``har_lr`` on three stored Binance folds.

For each fold this script rebuilds the cell's anchors through the data layer (the cell's own stored config, the plan
of ``data.plan``), computes the labels with ``data.unsigned_targets.labels_at`` and fits the baseline with
``evaluation.unsigned.fit_unsigned_baseline`` on the training block, then scores the out-of-sample block:

(a) on acc_recheck_v1's own features (``evaluation.unsigned.harx_features``, ``unsigned.py``'s ``HARX``) with its
    standardisation (``StandardScaler`` on the training rows with finite features, ``np.nan_to_num`` before the
    transform): the AUC must equal ``summary_unsigned.json``'s ``har_lr`` within 0.0005;
(b) on the network's features (``data.variance_context``: hour + minute / 60, 1e-12) standardised as the network's
    normaliser does (``fit_stats`` / ``standardise``): the effect of the definition on the AUC, reported;
(c) scikit-learn's ``LogisticRegression(C=1.0, max_iter=3000)`` on (a)'s features, as ``unsigned.py`` fits: the
    Newton solver against scikit-learn.

It also recomputes ``unsigned.py``'s ``TARG`` formulas verbatim at the scored bars and compares them with
``labels_at`` (equal labels expected), and checks the anchors against ``unsigned.py``'s (``train.start + 59 + i``) and
the stored ``predictions_oos.npz``'s ``anchor_bar``. Read-only on the main checkout's runs. Run from the worktree with
``PYTHONPATH=<worktree>/src``.
"""
from __future__ import annotations

import glob
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.core.unsigned import UNSIGNED_EVENTS
from neural_trade.data.plan import make_plan
from neural_trade.data.processor import DataProcessor, _shift_fold
from neural_trade.data.unsigned_targets import labels_at
from neural_trade.data.variance_context import bar_context, fit_stats, standardise
from neural_trade.evaluation.unsigned import auc, fit_unsigned_baseline, harx_features

MAIN = Path("D:/Разобрать/nt/neural_trade")
SUMMARY = MAIN / "runs/experiments/acc_recheck_v1/cpu_recheck/cpu-unsigned/summary_unsigned.json"
CELLS = MAIN / "runs/scenarios/acc_recheck_binance"
FOLDS = [-10, -9, -8]
TOL = 0.0005
W = 59


def cell_dir(fold):
    hits = [Path(x) for x in glob.glob(str(CELLS / f"*control__f{fold}__s0*")) if (Path(x) / "result.json").exists()]
    return hits[0]


def reference_targets(df, bars, steps):
    """``unsigned.py``'s TARG, verbatim, at ``bars``: {s: {event: bool array}} (NaN comparisons -> False)."""
    C = df["Close"].to_numpy(float)
    HI = df["High"].to_numpy(float)
    LO = df["Low"].to_numpy(float)
    N = len(C)
    r1 = np.concatenate([[0.0], np.diff(np.log(C))])
    cs = np.concatenate([[0.0], np.cumsum(r1 ** 2)])
    rv60 = np.full(N, np.nan)
    rv60[59:] = (cs[60:] - cs[:-60]) / 60
    SIG = np.sqrt(rv60)

    def fwd(x, h, fn):
        s = getattr(pd.Series(x).rolling(h), fn)().to_numpy()
        out = np.full(len(x), np.nan)
        out[:-h] = s[h:]
        return out

    out = {}
    for s in steps:
        rend = np.full(N, np.nan)
        rend[:-s] = C[s:] / C[:-s] - 1.0
        exc = np.maximum(fwd(HI, s, "max") / C - 1.0, 1.0 - fwd(LO, s, "min") / C)
        thr1 = SIG * math.sqrt(s)
        with np.errstate(invalid="ignore"):
            t = {"end_k1": np.abs(rend) > thr1, "end_k2": np.abs(rend) > 2 * thr1, "path_k1": exc > thr1,
                 "path_k2": exc > 2 * thr1, "big20": np.abs(rend) > 20e-4}
        out[s] = {k: v[bars] for k, v in t.items()}
    return out


def main():
    t0 = time.time()
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parents[3]).stdout.strip()
    print(f"git rev-parse HEAD: {head}")
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    worst = {"a": 0.0, "b": 0.0, "c": 0.0, "b_vs_a": 0.0}
    all_ok = True
    for fold in FOLDS:
        d = cell_dir(fold)
        cfg = Config.from_stored_yaml(d / "config.yaml")
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        dp = DataProcessor(cfg)
        df, _close = dp.load_and_prepare_data()
        plan = make_plan(cfg, df)
        fo = plan.fold(int(cfg.FOLD_INDEX))
        lo, hi = plan.read(fo)
        anchors = plan.anchors[lo:hi]
        fo = _shift_fold(fo, lo)
        tr, te = anchors[fo.train] - 1, anchors[fo.test] - 1
        b = meta["blocks"]
        ref_tr = b["train"]["start"] + W + np.arange(b["train"]["n"])
        with np.load(d / "predictions_oos.npz", allow_pickle=False) as z:
            stored_oos = np.asarray(z["extra__anchor_bar"], dtype=np.int64)
        anchors_ok = bool(np.array_equal(tr, ref_tr) and np.array_equal(te, stored_oos))
        steps = [int(s) for s in cfg.HORIZON_STEPS]
        lab_tr = labels_at(df, tr, steps, UNSIGNED_EVENTS)
        lab_te = labels_at(df, te, steps, UNSIGNED_EVENTS)
        # the labels against unsigned.py's TARG, verbatim
        ref_t = reference_targets(df, np.concatenate([tr, te]), steps)
        lab_all = np.concatenate([lab_tr, lab_te])
        mism = 0
        for i, s in enumerate(steps):
            for e, ev in enumerate(UNSIGNED_EVENTS):
                mine = lab_all[:, i, e]
                mism += int(np.sum(~np.isfinite(mine)) + np.sum(mine[np.isfinite(mine)].astype(bool)
                                                                 != ref_t[s][ev][np.isfinite(mine)]))
        # (a) HARX, unsigned.py's standardisation
        X = harx_features(df["Close"], df["timestamp"])
        Xtr, Xte = X[tr], X[te]
        ok = np.all(np.isfinite(Xtr), axis=1)
        mu, sd = Xtr[ok].mean(axis=0), Xtr[ok].std(axis=0)
        Ztr_a, Zte_a = (Xtr[ok] - mu) / sd, (np.nan_to_num(Xte) - mu) / sd
        base_a = fit_unsigned_baseline(Ztr_a, lab_tr[ok], UNSIGNED_EVENTS)
        p_a = base_a.logits(Zte_a)
        # (b) the network's features and standardisation
        ctx = bar_context(df)
        mean, std = fit_stats(ctx[tr])
        Ztr_b, Zte_b = standardise(ctx[tr], mean, std), standardise(ctx[te], mean, std)
        base_b = fit_unsigned_baseline(Ztr_b, lab_tr, UNSIGNED_EVENTS)
        p_b = base_b.logits(Zte_b)
        sc = StandardScaler().fit(Xtr[ok])
        print(f"\nfold {fold}  cell {d.name}\n  anchors equal unsigned.py's and the stored OOS block's: {anchors_ok}; "
              f"n_train {len(tr)} (finite HARX rows {int(ok.sum())}), n_oos {len(te)}; label mismatches against "
              f"unsigned.py's TARG: {mism}; missing context rows in train {int((~np.isfinite(ctx[tr])).any(1).sum())}")
        print(f"  {'h':3} {'event':8} {'har_lr':>9} {'(a) HARX':>9} {'a-ref':>9} {'(c) sklearn':>11} {'c-ref':>9} "
              f"{'(b) network':>11} {'b-ref':>9} {'b-a':>9}")
        all_ok &= anchors_ok and mism == 0
        for i, h in enumerate(("h0", "h1", "h2")):
            for e, ev in enumerate(UNSIGNED_EVENTS):
                y_tr, y_te = lab_tr[ok, i, e], lab_te[:, i, e]
                lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(Xtr[ok]), y_tr.astype(int))
                p_c = lr.decision_function(sc.transform(np.nan_to_num(Xte)))
                ref = float(summary["cells"][str(fold)]["h"][h][ev]["har_lr"])
                a_a, a_b, a_c = auc(p_a[:, i, e], y_te), auc(p_b[:, i, e], y_te), auc(p_c, y_te)
                worst["a"] = max(worst["a"], abs(a_a - ref))
                worst["b"] = max(worst["b"], abs(a_b - ref))
                worst["c"] = max(worst["c"], abs(a_c - ref))
                worst["b_vs_a"] = max(worst["b_vs_a"], abs(a_b - a_a))
                all_ok &= abs(a_a - ref) <= TOL
                print(f"  {h:3} {ev:8} {ref:9.6f} {a_a:9.6f} {a_a - ref:+9.6f} {a_c:11.6f} {a_c - ref:+9.6f} "
                      f"{a_b:11.6f} {a_b - ref:+9.6f} {a_b - a_a:+9.6f}")
    print(f"\nmax |(a) - har_lr| {worst['a']:.6f} (tolerance {TOL}); max |(c) sklearn - har_lr| {worst['c']:.6f}; "
          f"max |(b) network features - har_lr| {worst['b']:.6f}; max |(b) - (a)| {worst['b_vs_a']:.6f}")
    print(f"criterion 2 (anchors, labels and (a) within {TOL} on folds {FOLDS}): {'MET' if all_ok else 'NOT MET'}")
    print(f"seconds {time.time() - t0:.1f}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
