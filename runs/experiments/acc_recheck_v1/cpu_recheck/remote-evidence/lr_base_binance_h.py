"""Replicate the remote session's price-only 'base' logistic direction model (research/tsfm_eval/bench/incremental2.py:
past 1/5/15/60-min log returns, 60-min realised vol of 1-min returns, last 1-min high-low range) on a full year of
real Binance BTC/USDT 1-min bars (nt_fwd_data, 2025-10-01..2026-10-12), walk-forward with monthly expanding folds and a
purge, at the remote's horizons 1/5/15 and the MVP horizons 10/15/20. AUC with a day-block bootstrap CI and the
n_eff = N // h count. CPU only, read-only on the repo.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SRC = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
OUT = "D:/Разобрать/nt/acc_scratch/remote-evidence/lr_base_binance_" + "_".join(sys.argv[1:]) + ".json"
HS = [int(a) for a in sys.argv[1:]] or [1, 5, 10, 15, 20]
rs = np.random.default_rng(0)

df = pd.read_csv(SRC, parse_dates=["timestamp"])
df = df.set_index("timestamp").sort_index()
full = pd.date_range(df.index[0], df.index[-1], freq="1min")
gaps = len(full) - len(df)
df = df.reindex(full).ffill()
lc = np.log(df["close"].to_numpy(np.float64))
rng = (np.log(df["high"].to_numpy()) - np.log(df["low"].to_numpy())) * 1e4
r1 = np.diff(lc, prepend=lc[0]) * 1e4
n = len(lc)
t = np.arange(61, n - max(HS))
feat = np.column_stack([(lc[t] - lc[t - k]) * 1e4 for k in (1, 5, 15, 60)]
                       + [pd.Series(r1).rolling(60).std().to_numpy()[t], rng[t]])
month = df.index[t].to_period("M")
day = (df.index[t] - df.index[0]).days.to_numpy()
months = sorted(set(month))
res = {"rows": int(n), "filled_gaps": int(gaps), "first": str(df.index[0]), "last": str(df.index[-1])}
for h in HS:
    y_ret = (lc[t + h] - lc[t]) * 1e4
    keep = y_ret != 0
    y = (y_ret > 0).astype(int)
    s = np.full(len(t), np.nan)
    for m in months[2:]:                                  # first 2 months are training only
        te = (month == m)
        start = np.argmax(te)
        tr = np.zeros(len(t), bool)
        tr[: max(0, start - h - 60)] = True               # purge h + 60 bars before the test month
        tr &= keep
        mu, sd = feat[tr].mean(0), feat[tr].std(0) + 1e-9
        clf = LogisticRegression(C=1.0, max_iter=1000).fit((feat[tr] - mu) / sd, y[tr])
        s[te] = clf.predict_proba((feat[te] - mu) / sd)[:, 1]
    ev = keep & ~np.isnan(s)
    auc = roc_auc_score(y[ev], s[ev])
    # day-block bootstrap
    d_ev = day[ev]
    ud = np.unique(d_ev)
    idx_by_day = {d: np.where(d_ev == d)[0] for d in ud}
    ye, se = y[ev], s[ev]
    boots = []
    for _ in range(200):
        pick = rs.choice(ud, len(ud), replace=True)
        ii = np.concatenate([idx_by_day[d] for d in pick])
        boots.append(roc_auc_score(ye[ii], se[ii]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # per-month AUC (a fold-level view)
    per_m = {}
    for m in months[2:]:
        mm = ev & (month == m)
        if mm.sum() > 100:
            per_m[str(m)] = round(float(roc_auc_score(y[mm], s[mm])), 4)
    vals = np.array(list(per_m.values()))
    res[f"h{h}"] = {"n": int(ev.sum()), "n_eff": int(ev.sum() // h), "auc": round(float(auc), 4),
                    "ci95_dayblock": [round(float(lo), 4), round(float(hi), 4)],
                    "per_month": per_m, "months_above_0.5": int((vals > 0.5).sum()), "n_months": int(len(vals)),
                    "month_mean": round(float(vals.mean()), 4),
                    "month_t": round(float((vals.mean() - 0.5) / (vals.std(ddof=1) / np.sqrt(len(vals)))), 2)}
    print(h, res[f"h{h}"]["auc"], res[f"h{h}"]["ci95_dayblock"], res[f"h{h}"]["months_above_0.5"], "/",
          res[f"h{h}"]["n_months"], "t", res[f"h{h}"]["month_t"], flush=True)
json.dump(res, open(OUT, "w"), indent=1)
print("->", OUT)
