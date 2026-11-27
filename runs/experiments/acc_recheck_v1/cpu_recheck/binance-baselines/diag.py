"""Diagnostics and cheap hypothesis tests (label binance-baselines).

Usage: python diag.py <dataset> <out_dir> [n_jobs]
 1. univariate AUC of each raw feature per month (no fitting; sign kept) for close labels h 1/10/15/20/60
 2. LR coefficients (standardised) for K=3, lags and ind, h 15
 3. hypotheses on close_db5 labels h 10/15/20 (and close h60), K=3:
    - 'all_lr'   : LR on lags + ind (21 features)
    - 'norm_lr'  : LR on vol-normalised returns ret_k / rv60 (k=1,5,15,30,60) + rsi, bbp, madist, lrv15, lrv60,
                   volz, hour sin/cos
    - 'hgb'      : HistGradientBoosting on lags + ind (+ hour as int), early stopping on the last 15% of train
    - baseline 'lags_lr' recomputed in the same job for paired differences
 4. QLIKE with the trailing forecast floored at the 1st percentile of its training values (both forecasts floored
    the same way), for the HAR vs trailing comparison
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import baselines as B  # noqa: E402

HS = (1, 10, 15, 20, 60)
HYP_H = (10, 15, 20, 60)


def job(F, test_month, avail):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    tm = pd.Period(test_month, "M")
    t0, t1 = tm.start_time, (tm + 1).start_time
    ts = F.index
    is_test = (ts >= t0) & (ts < t1)
    uni, coefs, hyp, ql = [], [], [], []
    valid = F["valid60"].to_numpy()
    feats = B.LAG_COLS + B.IND_COLS
    for hh in HS:
        y = F[f"yc{hh}"].to_numpy()
        ok = valid & np.isfinite(y) & (y != 0) & is_test
        for c in feats + ["har1440"]:
            x = F[c].to_numpy()
            m = ok & np.isfinite(x)
            uni.append(dict(month=test_month, h=hh, feat=c, auc=float(B.auc((y[m] > 0).astype(int), x[m]))))
    K = 3
    first = tm - K
    if str(first) not in avail:
        return uni, coefs, hyp, ql
    is_train = (ts >= first.start_time) & (ts < t0)
    # normalised features
    rv = np.exp(F["lrv60"].to_numpy())
    N = pd.DataFrame(index=F.index)
    for k in (1, 5, 15, 30, 60):
        lc = F[f"lag{k}"] if f"lag{k}" in F else F[f"ret{k}"]
        N[f"n{k}"] = lc.to_numpy() / (rv * np.sqrt(k) + 1e-12)
    for c in ("rsi14", "bbp", "madist", "lrv15", "lrv60", "volz", "hsin", "hcos"):
        N[c] = F[c].to_numpy()
    for hh in HYP_H:
        tmin = ts + pd.Timedelta(minutes=hh)
        purge = tmin < t0
        y = F[f"yc{hh}"].to_numpy()
        thr = 5e-4 if hh != 60 else 0.0
        base = valid & np.isfinite(y) & (np.abs(y) > thr) & (y != 0)
        Xl = F[B.LAG_COLS].to_numpy()
        Xa = F[feats].to_numpy()
        Xn = N.to_numpy()
        Xg = np.column_stack([Xa, F["hour"].to_numpy()])
        ok = base & np.isfinite(Xa).all(1) & np.isfinite(Xn).all(1)
        tr, te = ok & is_train & purge, ok & is_test
        ytr, yte = (y[tr] > 0).astype(int), (y[te] > 0).astype(int)
        res = {}
        for name, X in (("lags_lr", Xl), ("all_lr", Xa), ("norm_lr", Xn)):
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), ytr)
            res[name] = m.predict_proba(sc.transform(X[te]))[:, 1]
            if hh == 15 and name in ("lags_lr", "all_lr"):
                cols = B.LAG_COLS if name == "lags_lr" else feats
                coefs.append(dict(month=test_month, model=name, **{c: float(v) for c, v in zip(cols, m.coef_[0])}))
        g = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=500,
                                           l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                           n_iter_no_change=20, random_state=0)
        g.fit(Xg[tr], ytr)
        res["hgb"] = g.predict_proba(Xg[te])[:, 1]
        for name, p in res.items():
            a = B.auc(yte, p)
            lo, hi, sd = B.boot_ci(B.auc, [yte, p], hh, seed=11 + hh)
            # paired difference vs lags_lr, block bootstrap
            if name != "lags_lr":
                pl = res["lags_lr"]
                dlo, dhi, dsd = B.boot_ci(lambda yy, p1, p2: B.auc(yy, p1) - B.auc(yy, p2), [yte, p, pl], hh, seed=13 + hh)
            else:
                dlo = dhi = dsd = np.nan
            hyp.append(dict(month=test_month, h=hh, model=name, n=int(te.sum()), auc=float(a), ci_lo=lo, ci_hi=hi,
                            d_vs_lags=float(a - B.auc(yte, res["lags_lr"])), d_lo=dlo, d_hi=dhi,
                            hgb_iters=int(g.n_iter_) if name == "hgb" else -1))
        # floored QLIKE
        y2 = y ** 2
        Xh = F[B.HAR_COLS].to_numpy()
        hd = pd.get_dummies(F["hour"]).to_numpy(dtype=float)[:, 1:]
        rvt = F["rv60pm"].to_numpy() * hh
        frv = F[f"frv{hh}"].to_numpy()
        okh = valid & np.isfinite(Xh).all(1) & np.isfinite(y2) & np.isfinite(rvt) & np.isfinite(frv)
        trh, teh = okh & is_train & purge, okh & is_test
        A = np.column_stack([np.ones(len(Xh)), Xh, hd])
        beta, *_ = np.linalg.lstsq(A[trh], np.log(frv[trh] + B.EPS_VAR), rcond=None)
        f = np.exp(A @ beta)
        fh = f * y2[trh].mean() / f[trh].mean()
        ft = rvt * y2[trh].mean() / rvt[trh].mean()
        for arr in (fh, ft):
            pass
        fl_h = np.percentile(fh[trh], 1)
        fl_t = np.percentile(ft[trh], 1)
        fhc, ftc = np.maximum(fh, fl_h), np.maximum(ft, fl_t)
        qh = np.log(fhc[teh]) + y2[teh] / fhc[teh]
        qt = np.log(ftc[teh]) + y2[teh] / ftc[teh]
        d = qh - qt
        lo, hi, sd = B.boot_ci(np.mean, [d], hh, seed=17 + hh)
        ql.append(dict(month=test_month, h=hh, dqlike_floored=float(d.mean()), d_lo=lo, d_hi=hi,
                       qlike_har=float(qh.mean()), qlike_trail=float(qt.mean()),
                       frac_trail_floored=float((ft[teh] < fl_t).mean())))
    return uni, coefs, hyp, ql


def main():
    ds, out = sys.argv[1], Path(sys.argv[2])
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    df, info = B.load(ds)
    F = B.features(df)
    del df
    avail = B.months_in(F)
    tests = [m for m in avail if m >= "2025-11"] if ds == "binance" else [m for m in avail if "2023-01" <= m <= "2025-07"]
    from joblib import Parallel, delayed

    jobs = []
    for m in tests:
        tm = pd.Period(m, "M")
        sl = F[(F.index >= (tm - 3).start_time) & (F.index < (tm + 1).start_time)]
        jobs.append(delayed(job)(sl, m, avail))
    res = Parallel(n_jobs=n_jobs, verbose=5)(jobs)
    for i, nm in enumerate(("uni", "coef", "hyp", "qlike")):
        pd.DataFrame([r for x in res for r in x[i]]).to_csv(out / f"{ds}_diag_{nm}.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
