"""long_linear_s1: do the 19 indicators know more about the next 10-20 minutes than the trailing returns, and how much does
more training data help? Monthly walk-forward over the long history (Bitstamp, UTC, 2018-2025-07), linear models only.

Test month t; training = the last D days before it (minus a one-day gap), one anchor every max(1, D // 60) minutes for long D.
Models (logistic, L2 fixed at C = 0.1 on standardised inputs clipped at 4; no early stop, so no validation block):
  ret    trailing returns over 1, 5, 10, 15, 20, 30, 59 bars and the log volatility of an hour (the project's price-only reference)
  ind    the 19 indicators of SeriesNet (textbook periods, seriesnet_s1.DIR_INIT)
  price  the 14 of them that use prices only;  flow = the 3 volume-flow ones + 2 volatility ratios
  both   ret + ind
Target: the sign of close[t+h] / close[t] - 1 where it is more than 5 bps; AUC on the same rows, every 5th minute.
Also stored per model and horizon: the mean signed move in bps when the model is in its most confident 1%, 5% and 20% of the
month's bars (gross, before costs), the raw material of a break-even picture.
Run: python run.py <out json> <days,...> <models,...> [procs]
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA = Path("D:/Разобрать/nt/nt_hyp_data/deep/bitstamp")
H = (10, 15, 20, 60, 240)
DB = 5e-4
FLOW = [11, 12, 13, 17, 18]
PRICE = [i for i in range(19) if i not in FLOW]


def auc(u, s):
    r = pd.Series(s).rank().to_numpy()
    n1 = int(u.sum())
    return float((r[u].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(u) - n1))) if 0 < n1 < len(u) else float("nan")


def features(model, a, ld):
    lc, ind, lvar = ld("lc"), ld("ind"), ld("lvar")
    if model in ("ret", "both"):
        R = np.column_stack([lc[a] - lc[a - k] for k in (1, 5, 10, 15, 20, 30, 59)] + [0.5 * lvar[a, 2]])
        if model == "ret":
            return R
        return np.column_stack([R, ind[a]])
    X = np.asarray(ind[a], np.float64)
    return X if model == "ind" else X[:, PRICE if model == "price" else FLOW]


def month(args):
    m, days, models = args
    from sklearn.linear_model import LogisticRegression
    cache = {}

    def ld(k):
        if k not in cache:
            cache[k] = np.log(np.load(DATA / "close.npy")) if k == "lc" else np.load(DATA / f"{k}.npy", mmap_mode="r")
        return cache[k]

    minute, ok = ld("minute"), ld("ok")
    m0 = int(minute[0])
    p = pd.Period(m, "M")
    lo, hi = (int(x.value // 60_000_000_000) - m0 for x in (p.start_time, (p + 1).start_time))
    te = np.arange(lo, min(hi, len(ok)), 5)
    te = te[ok[te]]
    out = {"n_test": len(te), "vol": float(np.sqrt(np.mean(np.asarray(ld("futrv")[te, 2])) / 20) * 1e4)}
    ft = np.asarray(ld("fut")[te], np.float64)
    for d in days:
        a = np.arange(max(lo - 1440 - d * 1440, 1500), lo - 1440, max(1, d // 60))
        a = a[ok[a]]
        if len(a) < 0.6 * d * 1440 / max(1, d // 60):
            continue
        fr = np.asarray(ld("fut")[a], np.float64)
        for model in models:
            X, Xt = features(model, a, ld), features(model, te, ld)
            mu, sd = X.mean(0), X.std(0) + 1e-12
            X, Xt = np.clip((X - mu) / sd, -4, 4), np.clip((Xt - mu) / sd, -4, 4)
            A, G = [], []
            for j in range(len(H)):
                k = np.abs(fr[:, j]) > DB
                # C scaled to the sample: the same prior strength per 40,000 rows
                s = LogisticRegression(C=0.1 * 40000 / max(k.sum(), 1), max_iter=200, tol=1e-3).fit(X[k], fr[k, j] > 0).decision_function(Xt)
                q = np.abs(ft[:, j]) > DB
                A.append(auc(ft[q, j] > 0, s[q]))
                e = np.abs(s - np.median(s))
                side = np.sign(s - np.median(s))
                G.append([float(1e4 * np.mean((side * ft[:, j])[e >= np.quantile(e, 1 - f)])) for f in (.01, .05, .2)])
            out[f"{model}_{d}"] = dict(auc=A, gross=G)
    return m, out


def main(out, days, models, procs="6"):
    t0 = time.time()
    days, models = [int(x) for x in days.split(",")], models.split(",")
    months = [str(p) for p in pd.period_range("2018-01", "2025-07", freq="M")]
    allr = {}
    with ProcessPoolExecutor(int(procs)) as ex:
        for m, r in ex.map(month, [(m, days, models) for m in months], chunksize=1):
            allr[m] = r
    json.dump(allr, open(out, "w", encoding="utf-8"))
    print(f"{len(allr)} months, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
