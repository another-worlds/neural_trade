"""Honest monthly walk-forward baselines on 1-minute BTC data (label binance-baselines).

Usage: python baselines.py <dataset> <out_dir> [n_jobs]
  dataset = binance  -> nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv, test months 2025-11..2026-10
  dataset = long     -> neural_trade/Bitcoin_BTCUSDT.csv, rows < 2025-07-20, test months 2023-01..2025-07

(a) direction: logistic regression, (i) logreg_lags features (src/neural_trade/evaluation/baselines.py:25-44:
    trailing log returns over {1,5,10,15,20,30,59} + std of 1-bar log returns in the 60-bar window), (ii) 13
    last-bar indicator features. Fit on the preceding K = 1 or 3 calendar months (purged: label end < test
    start), AUC on the test month with a moving-block bootstrap CI (block = horizon).
    Labels: close  = log c[t+h] - log c[t];  nextopen = log c[t+h] - log o[t+1]. Exact zeros dropped.
    Deadband variant (project's DIR_DEADBAND_BPS = 5, config.py:724): close label, |ret| > 5 bps, h in 10/15/20.
(b) magnitude: HAR-log on per-minute RV over 15/60/240/1440 min + hour dummies, target log future RV over h;
    forecasts of move^2 level-calibrated on train. Spearman vs |move| and vs future RV; QLIKE (log f + r2/f)
    against the trailing rv60 * h baseline (also level-calibrated on train).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("D:/Разобрать/nt")
HORIZONS = (1, 5, 10, 15, 20, 30, 60)
DB_HORIZONS = (10, 15, 20)
LAGS = (1, 5, 10, 15, 20, 30, 59)
NBOOT = 200
EPS_VAR = 1e-10
LONG_CUTOFF = pd.Timestamp("2025-07-20 00:00:00")


# ----------------------------------------------------------------------------------------------- data
def load(dataset: str):
    if dataset == "binance":
        p = ROOT / "nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
        df = pd.read_csv(p)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        lo, hi = df["timestamp"].min(), df["timestamp"].max() + pd.Timedelta(minutes=1)
    else:
        p = ROOT / "neural_trade/Bitcoin_BTCUSDT.csv"
        chunks = []
        for ch in pd.read_csv(p, chunksize=500_000):
            ch["timestamp"] = pd.to_datetime(ch["timestamp"])
            ch = ch[(ch["timestamp"] >= "2022-09-01") & (ch["timestamp"] < LONG_CUTOFF)]
            if len(ch):
                chunks.append(ch)
        df = pd.concat(chunks)
        lo, hi = pd.Timestamp("2022-09-01"), LONG_CUTOFF
    df = df.sort_values("timestamp")
    ndup = int(df["timestamp"].duplicated().sum())
    df = df.drop_duplicates("timestamp", keep="last").set_index("timestamp")
    grid = pd.date_range(lo.floor("min"), hi.floor("min") - pd.Timedelta(minutes=1), freq="min")
    present = df.index.isin(grid)
    df = df[present].reindex(grid)
    miss = df["close"].isna().to_numpy()
    # gap runs
    runs = []
    if miss.any():
        d = np.diff(np.concatenate([[0], miss.astype(int), [0]]))
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        runs = sorted(zip((en - st).tolist(), [str(grid[s]) for s in st]), reverse=True)
    v = df["volume"].to_numpy()
    c = df["close"].to_numpy()
    flat = (df["high"] == df["low"]).to_numpy()
    info = {
        "dataset": dataset, "file": str(p), "rows_in_span": int((~miss).sum()), "grid_minutes": len(grid),
        "first": str(grid[0]), "last": str(grid[-1]), "duplicates_dropped": ndup,
        "missing_minutes": int(miss.sum()), "n_gap_runs": len(runs), "longest_gaps": runs[:10],
        "zero_volume_frac": float(np.nanmean(v[~miss] == 0)),
        "flat_bar_frac_high_eq_low": float(np.mean(flat[~miss])),
        "zero_1m_close_return_frac": float(np.nanmean(np.diff(c)[~np.isnan(np.diff(c))] == 0)),
        "open_eq_prev_close_frac": float(np.nanmean((df["open"].to_numpy()[1:] == c[:-1])[~np.isnan(c[:-1]) & ~miss[1:]])),
        "median_abs_open_minus_prev_close_bps": float(np.nanmedian(np.abs(np.log(df["open"].to_numpy()[1:] / c[:-1])) * 1e4)),
    }
    return df, info


def features(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c, v = (df[k] for k in ("open", "high", "low", "close", "volume"))
    lc = np.log(c)
    r1 = lc.diff()
    F = pd.DataFrame(index=df.index)
    # validity: the full 60-bar window (61 closes) present
    F["valid60"] = r1.rolling(60).count() == 60
    # (i) logreg_lags features
    for k in LAGS:
        F[f"lag{k}"] = lc - lc.shift(k)
    F["lagvol"] = r1.rolling(59).std(ddof=0)
    # (ii) indicator features
    for k in (1, 5, 15, 60):
        F[f"ret{k}"] = lc - lc.shift(k)
    dc = c.diff()
    up = dc.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-dc).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    F["rsi14"] = 100 - 100 / (1 + up / (dn + 1e-12))
    sma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std(ddof=0)
    F["bbp"] = (c - sma20) / (2 * sd20 + 1e-9 * c)
    F["madist"] = lc - np.log(c.rolling(60).mean())
    r2 = r1 ** 2
    F["lrv15"] = 0.5 * np.log(r2.rolling(15).mean() + EPS_VAR)
    F["lrv60"] = 0.5 * np.log(r2.rolling(60).mean() + EPS_VAR)
    F["lrange"] = np.log1p(np.log(h / l) * 1e4)
    lv = np.log(v + 0.01)
    F["volz"] = (lv - lv.rolling(60).mean()) / (lv.rolling(60).std() + 1e-6)
    hr = df.index.hour.to_numpy()
    F["hsin"] = np.sin(2 * np.pi * hr / 24)
    F["hcos"] = np.cos(2 * np.pi * hr / 24)
    F["hour"] = hr
    # HAR regressors: per-minute RV over windows (>= 90% of minutes present)
    for w in (15, 60, 240, 1440):
        F[f"har{w}"] = np.log(r2.rolling(w, min_periods=int(0.9 * w)).mean() + EPS_VAR)
    F["rv60pm"] = r2.rolling(60).mean()
    # labels
    lo_ = np.log(o)
    for hh in HORIZONS:
        F[f"yc{hh}"] = lc.shift(-hh) - lc
        F[f"yo{hh}"] = lc.shift(-hh) - lo_.shift(-1)
        # future RV over the h bars (all present)
        F[f"frv{hh}"] = r2.rolling(hh, min_periods=hh).sum().shift(-hh)
    return F


LAG_COLS = [f"lag{k}" for k in LAGS] + ["lagvol"]
IND_COLS = ["ret1", "ret5", "ret15", "ret60", "rsi14", "bbp", "madist", "lrv15", "lrv60", "lrange", "volz",
            "hsin", "hcos"]
HAR_COLS = ["har15", "har60", "har240", "har1440"]


# ------------------------------------------------------------------------------------------ statistics
def auc(y, p):
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    n1 = float(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def block_idx(n, L, rng):
    nb = int(np.ceil(n / L))
    st = rng.integers(0, max(n - L, 1), nb)
    return (st[:, None] + np.arange(L)[None, :]).ravel()[:n]


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def boot_ci(fn, arrays, L, seed):
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(NBOOT):
        ix = block_idx(n, L, rng)
        vals.append(fn(*[a[ix] for a in arrays]))
    vals = np.array(vals)
    vals = vals[np.isfinite(vals)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), float(vals.std())


# ----------------------------------------------------------------------------------------------- jobs
def month_job(F: pd.DataFrame, test_month: str, months_avail: list):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    tm = pd.Period(test_month, "M")
    t0, t1 = tm.start_time, (tm + 1).start_time
    rows_auc, rows_har = [], []
    ts = F.index
    is_test = (ts >= t0) & (ts < t1)
    for K in (1, 3):
        first = tm - K
        if str(first) not in months_avail:
            continue
        is_train = (ts >= first.start_time) & (ts < t0)
        for hh in HORIZONS:
            tmin = ts + pd.Timedelta(minutes=hh)
            purge_ok = tmin < t0          # label end strictly before the test month
            for lab in ("close", "nextopen") + (("close_db5",) if hh in DB_HORIZONS else ()):
                ycol = f"yo{hh}" if lab == "nextopen" else f"yc{hh}"
                yv = F[ycol].to_numpy()
                thr = 5e-4 if lab == "close_db5" else 0.0
                base = F["valid60"].to_numpy() & np.isfinite(yv) & (np.abs(yv) > thr) & (yv != 0)
                for fs, cols in (("lags", LAG_COLS), ("ind", IND_COLS)):
                    X = F[cols].to_numpy()
                    ok = base & np.isfinite(X).all(1)
                    tr = ok & is_train & purge_ok
                    te = ok & is_test
                    if tr.sum() < 1000 or te.sum() < 1000:
                        continue
                    sc = StandardScaler().fit(X[tr])
                    ytr = (yv[tr] > 0).astype(int)
                    yte = (yv[te] > 0).astype(int)
                    m = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X[tr]), ytr)
                    p = m.predict_proba(sc.transform(X[te]))[:, 1]
                    a = auc(yte, p)
                    lo, hi, sd = boot_ci(auc, [yte, p], hh, seed=hh * 100 + K)
                    # in-sample AUC for reference
                    ptr = m.predict_proba(sc.transform(X[tr]))[:, 1]
                    rows_auc.append(dict(month=test_month, K=K, h=hh, label=lab, fs=fs, n=int(te.sum()),
                                         n_eff=int(te.sum() // hh), up_rate=float(yte.mean()), auc=float(a),
                                         ci_lo=lo, ci_hi=hi, boot_sd=sd, auc_train=float(auc(ytr, ptr)),
                                         brier=float(np.mean((p - yte) ** 2)),
                                         brier_prior=float(np.mean((ytr.mean() - yte) ** 2))))
            # ---- HAR magnitude (label-free of 'lab'; uses close move)
            y2 = F[f"yc{hh}"].to_numpy() ** 2
            frv = F[f"frv{hh}"].to_numpy()
            Xh = F[HAR_COLS].to_numpy()
            hd = pd.get_dummies(F["hour"]).to_numpy(dtype=float)[:, 1:]
            rvt = F["rv60pm"].to_numpy() * hh
            ok = F["valid60"].to_numpy() & np.isfinite(Xh).all(1) & np.isfinite(y2) & np.isfinite(frv) & np.isfinite(rvt)
            tr = ok & is_train & purge_ok
            te = ok & is_test
            if tr.sum() < 1000 or te.sum() < 1000:
                continue
            A = np.column_stack([np.ones(len(Xh)), Xh, hd])
            ylog = np.log(frv + EPS_VAR)
            beta, *_ = np.linalg.lstsq(A[tr], ylog[tr], rcond=None)
            f = np.exp(A @ beta)
            c_har = y2[tr].mean() / f[tr].mean()
            c_tr = y2[tr].mean() / (rvt[tr].mean() + EPS_VAR)
            fh = f * c_har
            ft = rvt * c_tr + EPS_VAR
            r2te, fhte, ftte, frvte = y2[te], fh[te], ft[te], frv[te]
            absm = np.sqrt(r2te)
            q_h = np.log(fhte) + r2te / fhte
            q_t = np.log(ftte) + r2te / ftte
            # QLIKE on future RV (less noisy target), forecasts re-levelled to frv on train
            fh2 = f * (frv[tr].mean() / f[tr].mean())
            ft2 = rvt * (frv[tr].mean() / (rvt[tr].mean() + EPS_VAR)) + EPS_VAR
            q2_h = np.log(fh2[te]) + frvte / fh2[te]
            q2_t = np.log(ft2[te]) + frvte / ft2[te]
            s_h = spearman(fhte, absm)
            s_t = spearman(ftte, absm)
            lo, hi, sd = boot_ci(spearman, [fhte, absm], hh, seed=7 + hh + K)
            rows_har.append(dict(month=test_month, K=K, h=hh, n=int(te.sum()), n_eff=int(te.sum() // hh),
                                 sp_har_abs=s_h, sp_har_ci_lo=lo, sp_har_ci_hi=hi, sp_har_boot_sd=sd,
                                 sp_trail_abs=s_t, sp_har_frv=spearman(fhte, frvte),
                                 sp_trail_frv=spearman(ftte, frvte),
                                 qlike_har=float(q_h.mean()), qlike_trail=float(q_t.mean()),
                                 dqlike=float((q_h - q_t).mean()),
                                 dqlike_frv=float((q2_h - q2_t).mean()),
                                 beta=[float(b) for b in beta[:5]]))
    return rows_auc, rows_har


def months_in(F: pd.DataFrame):
    m = F.index.to_period("M")
    cnt = pd.Series(1, index=m).groupby(level=0).sum()
    return [str(k) for k, v in cnt.items() if v > 7 * 1440]


def main():
    dataset, out = sys.argv[1], Path(sys.argv[2])
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    df, info = load(dataset)
    (out / f"{dataset}_datainfo.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1), flush=True)
    F = features(df)
    del df
    avail = months_in(F)
    if dataset == "binance":
        tests = [m for m in avail if m >= "2025-11"]
    else:
        tests = [m for m in avail if "2023-01" <= m <= "2025-07"]
    print("months", avail, "tests", tests, f"{time.time() - t:.0f}s", flush=True)
    from joblib import Parallel, delayed

    jobs = []
    for m in tests:
        tm = pd.Period(m, "M")
        sl = F[(F.index >= (tm - 3).start_time) & (F.index < (tm + 1).start_time)]
        jobs.append(delayed(month_job)(sl, m, avail))
    res = Parallel(n_jobs=n_jobs, verbose=5)(jobs)
    A = pd.DataFrame([r for ra, _ in res for r in ra])
    H = pd.DataFrame([r for _, rh in res for r in rh])
    A.to_csv(out / f"{dataset}_auc_monthly.csv", index=False)
    H.to_csv(out / f"{dataset}_har_monthly.csv", index=False)
    print(f"done {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
