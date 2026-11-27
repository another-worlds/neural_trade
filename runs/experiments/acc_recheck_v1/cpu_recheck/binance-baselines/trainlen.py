"""How much does a short training block cost a linear baseline? (label binance-baselines)

Usage: python trainlen.py <dataset> <out_dir> [n_jobs]
For each test month: LR (lags and ind features) fit on the preceding 7, 14, 30, 90 days (purged), close_db5 labels at
h 10/15/20; AUC on the test month. Also the per-sample decile spread of the forward return for the 90-day lags model
(mean forward log return of the top minus bottom decile of P(up), in bps) as a tradability scale.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import baselines as B  # noqa: E402

DAYS = (7, 14, 30, 90)
HH = (10, 15, 20)


def job(F, test_month):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    tm = pd.Period(test_month, "M")
    t0, t1 = tm.start_time, (tm + 1).start_time
    ts = F.index
    is_test = (ts >= t0) & (ts < t1)
    valid = F["valid60"].to_numpy()
    rows = []
    for hh in HH:
        purge = (ts + pd.Timedelta(minutes=hh)) < t0
        y = F[f"yc{hh}"].to_numpy()
        base = valid & np.isfinite(y) & (np.abs(y) > 5e-4)
        yall = F[f"yc{hh}"].to_numpy()
        for fs, cols in (("lags", B.LAG_COLS), ("ind", B.IND_COLS)):
            X = F[cols].to_numpy()
            ok = base & np.isfinite(X).all(1)
            te = ok & is_test
            yte = (y[te] > 0).astype(int)
            for d in DAYS:
                tr = ok & purge & (ts >= t0 - pd.Timedelta(days=d)) & (ts < t0)
                sc = StandardScaler().fit(X[tr])
                m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X[tr]), (y[tr] > 0).astype(int))
                p = m.predict_proba(sc.transform(X[te]))[:, 1]
                r = dict(month=test_month, h=hh, fs=fs, days=d, n_train=int(tr.sum()), auc=float(B.auc(yte, p)))
                if d == 90:
                    # decile spread on ALL valid test bars (no deadband), forward log return in bps
                    okall = valid & np.isfinite(yall) & np.isfinite(X).all(1) & is_test
                    pa = m.predict_proba(sc.transform(X[okall]))[:, 1]
                    ya = yall[okall] * 1e4
                    q1, q9 = np.quantile(pa, [0.1, 0.9])
                    r["top_bps"] = float(ya[pa >= q9].mean())
                    r["bot_bps"] = float(ya[pa <= q1].mean())
                    r["mean_abs_bps"] = float(np.abs(ya).mean())
                rows.append(r)
    return rows


def main():
    ds, out = sys.argv[1], Path(sys.argv[2])
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    df, _ = B.load(ds)
    F = B.features(df)
    del df
    avail = B.months_in(F)
    tests = [m for m in avail if m >= "2026-01"] if ds == "binance" else [m for m in avail if "2023-01" <= m <= "2025-07"]
    from joblib import Parallel, delayed

    jobs = []
    for m in tests:
        tm = pd.Period(m, "M")
        sl = F[(F.index >= tm.start_time - pd.Timedelta(days=92)) & (F.index < (tm + 1).start_time)]
        jobs.append(delayed(job)(sl, m))
    res = Parallel(n_jobs=n_jobs, verbose=5)(jobs)
    pd.DataFrame([r for x in res for r in x]).to_csv(out / f"{ds}_trainlen.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
