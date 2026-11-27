"""Provenance statistics for the long file vs Binance BTC/USDT. Reads only; no model. Bars after 2025-07-20
of the long file are used only for descriptive data-integrity stats (gaps, decimals), never for a model."""
import json
import numpy as np
import pandas as pd

R = "D:/Разобрать/nt/"
OUT = R + "acc_scratch/provenance/"
res = {}


def load(path, tcol="timestamp"):
    df = pd.read_csv(path)
    if tcol not in df.columns:
        tcol = "datetime"
    t = pd.to_datetime(df[tcol].astype(str).str.replace("+00:00", "", regex=False))
    df["ts"] = t
    return df.drop(columns=[c for c in ("timestamp", "datetime") if c in df.columns])


L = load(R + "neural_trade/Bitcoin_BTCUSDT.csv")
B6 = load(R + "nt_fwd_data/BTCUSDT_1m_2025-06.csv")
B10 = load(R + "nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv")
BC = load(R + "neural_trade/binance_btcusdt_1min_ccxt.csv")

# ---------- integrity: duplicates, gaps, monotonic
def integrity(df, name):
    ts = df["ts"]
    d = ts.diff().dt.total_seconds().div(60)
    dup = int(ts.duplicated().sum())
    nonmono = int((d < 0).sum())
    gaps = d[d > 1]
    full = pd.date_range(ts.min(), ts.max(), freq="1min")
    missing = len(full) - ts.nunique()
    big = df.loc[gaps.sort_values(ascending=False).index[:15], "ts"]
    return {"rows": len(df), "first": str(ts.min()), "last": str(ts.max()), "duplicates": dup,
            "non_monotonic": nonmono, "n_gaps": int(len(gaps)), "missing_minutes": int(missing),
            "largest_gaps": [{"end": str(t), "minutes_skipped": float(d.loc[i] - 1)} for i, t in big.items()]}


for name, df in [("long", L), ("binance_2025_06", B6), ("binance_2025_10on", B10), ("binance_ccxt_repo", BC)]:
    res.setdefault("integrity", {})[name] = integrity(df, name)
# duplicates / missing per year in long
L["year"] = L["ts"].dt.year
dy = {}
for y, g in L.groupby("year"):
    ts = g["ts"]
    span = pd.date_range(ts.min().floor("D"), ts.max().ceil("D") - pd.Timedelta("1min"), freq="1min")
    dy[int(y)] = {"rows": len(g), "dup": int(ts.duplicated().sum()), "missing_vs_calendar": int(len(span) - ts.nunique())}
res["long_by_year_rows"] = dy


# ---------- stale-price signature by period
def stale(df):
    c = df["close"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    ts = df["ts"]
    contig = (ts.diff().dt.total_seconds() == 60).to_numpy()
    r = np.full(len(c), np.nan)
    r[1:] = np.log(c[1:] / c[:-1])
    r[~contig] = np.nan
    ok = ~np.isnan(r)
    rr = r[ok]
    # lag-1 autocorr over contiguous pairs
    a = r[1:]
    b = r[:-1]
    m = ~np.isnan(a) & ~np.isnan(b)
    ac1 = float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 10 else np.nan
    n = int(m.sum())
    # noise: block bootstrap over days of the lag-1 product (simple: SE by day-blocks)
    day = ts.dt.floor("D").to_numpy()[1:][m]
    x = (a[m] - a[m].mean()) * (b[m] - b[m].mean())
    s2 = a[m].var()
    dfx = pd.DataFrame({"d": day, "x": x})
    dm = dfx.groupby("d")["x"].agg(["sum", "count"])
    rho_d = dm["sum"] / s2
    nd = len(dm)
    se_block = float(np.sqrt(((rho_d - dm["count"] * ac1) ** 2).sum()) / n) if nd > 2 else np.nan
    # 10-bar return autocorr of non-overlapping 10-bar returns (h0 scale)
    dprice = np.diff(c)
    zero_ret = float(np.mean(dprice == 0))
    tick = np.abs(dprice[dprice != 0])
    dec = df["close"].astype(str).str.split(".").str[1].fillna("").str.rstrip("0").str.len()
    return {"n": len(df), "zero_volume_share": float(np.mean(v == 0)), "unchanged_close_share": zero_ret,
            "ohlc_flat_share": float(np.mean((df["high"] == df["low"]).to_numpy())),
            "median_volume": float(np.median(v)), "mean_volume": float(np.mean(v)),
            "min_abs_close_change": float(tick.min()) if len(tick) else np.nan,
            "share_close_integer": float(np.mean(np.mod(c, 1) == 0)),
            "max_decimals": int(dec.max()), "median_decimals": float(dec.median()),
            "ret_std_bps": float(np.nanstd(rr) * 1e4),
            "lag1_autocorr": ac1, "lag1_se_iid": float(1 / np.sqrt(n)), "lag1_se_dayblock": se_block,
            "n_pairs": n, "n_days": nd}


by_year = {}
for y, g in L.groupby("year"):
    by_year[int(y)] = stale(g.reset_index(drop=True))
res["long_stale_by_year"] = by_year
# regimes
L_pre = L[L["ts"] < "2024-09-13 08:00"]
res["long_stale_regimes"] = {
    "2022-08-10..2024-09-13 (tick $1?, shifted clock)": stale(L[(L["ts"] >= "2022-08-11") & (L["ts"] < "2024-09-13")].reset_index(drop=True)),
    "2024-09-14..2025-07-20 (post splice, allowed span)": stale(L[(L["ts"] >= "2024-09-14") & (L["ts"] < "2025-07-21")].reset_index(drop=True)),
    "2017..2022-08-09 (tick $0.01?)": stale(L[L["ts"] < "2022-08-10"].reset_index(drop=True)),
    "capacity_v1 judgement OOS 2023-01-13..2023-03-15": stale(L[(L["ts"] >= "2023-01-13") & (L["ts"] < "2023-03-16")].reset_index(drop=True)),
    "loss_prune_v1 judgement OOS 2023-12-08..2024-03-02": stale(L[(L["ts"] >= "2023-12-08") & (L["ts"] < "2024-03-03")].reset_index(drop=True)),
}
L6 = L[(L["ts"] >= "2025-06-01") & (L["ts"] < "2025-07-01")].reset_index(drop=True)
res["june2025"] = {"long": stale(L6), "binance": stale(B6)}
res["binance_2025_10on"] = stale(B10[B10["ts"] < "2026-10-01"].reset_index(drop=True))
res["binance_ccxt_repo"] = stale(BC)

# decimals evidence around the tick change
win = L[(L["ts"] >= "2022-08-05") & (L["ts"] < "2022-08-16")].copy()
win["d"] = win["ts"].dt.floor("D")
res["tick_change_daily"] = {str(k): float(np.mean(np.mod(g["close"].to_numpy(float), 1) == 0)) for k, g in win.groupby("d")}
# first day from which all closes are integer
ldec = L[["ts", "close"]].copy()
ldec["int"] = np.mod(ldec["close"].to_numpy(float), 1) == 0
ldec["d"] = ldec["ts"].dt.floor("D")
dint = ldec.groupby("d")["int"].mean()
nonint_days = dint[dint < 1.0]
res["last_day_with_noninteger_close"] = str(nonint_days.index.max())
res["first_day_all_integer_after"] = str(dint[(dint == 1.0) & (dint.index > nonint_days.index.max())].index.min()) if len(dint[dint.index > nonint_days.index.max()]) else None

# ---------- intraday volume profile by hour, per year (share of daily volume per hour-of-day), long file
L["hour"] = L["ts"].dt.hour
L["minute"] = L["ts"].dt.minute
prof = {}
for y, g in L.groupby("year"):
    h = g.groupby("hour")["volume"].sum()
    prof[int(y)] = (h / h.sum()).round(4).tolist()
res["long_hour_volume_share"] = prof
# split 2024 at the splice
for lab, g in [("2024_pre_splice", L[(L["ts"] >= "2024-01-01") & (L["ts"] < "2024-09-13")]),
               ("2024_post_splice", L[(L["ts"] >= "2024-09-14") & (L["ts"] < "2025-01-01")]),
               ("2025_to_07_20", L[(L["ts"] >= "2025-01-01") & (L["ts"] < "2025-07-21")])]:
    h = g.groupby("hour")["volume"].sum()
    prof[lab] = (h / h.sum()).round(4).tolist()
for lab, df in [("binance_2025_06", B6), ("binance_2025_10on", B10)]:
    h = df.groupby(df["ts"].dt.hour)["volume"].sum()
    prof[lab] = (h / h.sum()).round(4).tolist()

# minute-of-day spike location: per-minute-of-day mean volume share; locate the US equity open (13:30/14:30 UTC)
def mod_profile(g):
    mod = g["ts"].dt.hour * 60 + g["ts"].dt.minute
    v = g.groupby(mod)["volume"].mean()
    return v


spikes = {}
for lab, g in [("2018", L[L["year"] == 2018]), ("2019", L[L["year"] == 2019]), ("2021", L[L["year"] == 2021]),
               ("2023", L[L["year"] == 2023]), ("2024_pre", L[(L["ts"] >= "2024-01-01") & (L["ts"] < "2024-09-13")]),
               ("2024_post", L[(L["ts"] >= "2024-09-14") & (L["ts"] < "2025-01-01")]),
               ("2025_to_0720", L[(L["ts"] >= "2025-01-01") & (L["ts"] < "2025-07-21")]),
               ("binance_06", B6), ("binance_10on", B10)]:
    v = mod_profile(g)
    ratio = v / v.rolling(31, center=True, min_periods=5).median()
    top = ratio.sort_values(ascending=False).head(8)
    spikes[lab] = [{"minute_of_day": int(k), "hhmm": f"{int(k)//60:02d}:{int(k)%60:02d}", "ratio_to_local_median": round(float(x), 2)} for k, x in top.items()]
res["minute_of_day_volume_spikes"] = spikes

# US-equity-open spike by DST: split by US DST state (second Sunday March .. first Sunday Nov)
def us_dst(ts):
    y = ts.dt.year
    out = np.zeros(len(ts), bool)
    for yy in np.unique(y):
        mar = pd.Timestamp(f"{yy}-03-01")
        start = mar + pd.Timedelta(days=(6 - mar.dayofweek) % 7 + 7)
        nov = pd.Timestamp(f"{yy}-11-01")
        end = nov + pd.Timedelta(days=(6 - nov.dayofweek) % 7)
        sel = (y == yy).to_numpy()
        tt = ts[sel]
        out[sel] = ((tt >= start) & (tt < end)).to_numpy()
    return out


L["dst"] = us_dst(L["ts"])
dsts = {}
for lab, g in [("2019", L[L["year"] == 2019]), ("2021", L[L["year"] == 2021]), ("2023", L[L["year"] == 2023]),
               ("2024_pre", L[(L["ts"] >= "2024-01-01") & (L["ts"] < "2024-09-13")]),
               ("2024_post_2025_0720", L[(L["ts"] >= "2024-09-14") & (L["ts"] < "2025-07-21")])]:
    for st in (True, False):
        gg = g[g["dst"] == st]
        if len(gg) < 10000:
            continue
        gg = gg[gg["ts"].dt.dayofweek < 5]
        v = mod_profile(gg)
        ratio = v / v.rolling(31, center=True, min_periods=5).median()
        top = ratio.sort_values(ascending=False).head(5)
        dsts[f"{lab}_{'DST' if st else 'STD'}_weekdays"] = [f"{int(k)//60:02d}:{int(k)%60:02d} x{float(x):.2f}" for k, x in top.items()]
for lab, df in [("binance_06", B6), ("binance_10on", B10)]:
    d = df.copy()
    d["dst"] = us_dst(d["ts"])
    for st in (True, False):
        gg = d[(d["dst"] == st) & (d["ts"].dt.dayofweek < 5)]
        if len(gg) < 10000:
            continue
        v = mod_profile(gg)
        ratio = v / v.rolling(31, center=True, min_periods=5).median()
        top = ratio.sort_values(ascending=False).head(5)
        dsts[f"{lab}_{'DST' if st else 'STD'}_weekdays"] = [f"{int(k)//60:02d}:{int(k)%60:02d} x{float(x):.2f}" for k, x in top.items()]
res["equity_open_spikes_by_dst"] = dsts

# ---------- jumps at DST seams: |1-min log return| at file-time 08:00 on US DST-change dates vs distribution
c = L["close"].to_numpy(float)
o = L["open"].to_numpy(float)
lr = np.full(len(c), np.nan)
lr[1:] = np.log(c[1:] / c[:-1])
L["lr"] = lr
L["gapret"] = np.r_[np.nan, np.log(o[1:] / c[:-1])]  # open vs previous close
seam = []
for yy in range(2017, 2026):
    mar = pd.Timestamp(f"{yy}-03-01")
    s = mar + pd.Timedelta(days=(6 - mar.dayofweek) % 7 + 7)
    nov = pd.Timestamp(f"{yy}-11-01")
    e = nov + pd.Timedelta(days=(6 - nov.dayofweek) % 7)
    for d in (s, e):
        w = L[(L["ts"] >= d) & (L["ts"] < d + pd.Timedelta("1D"))]
        if not len(w):
            continue
        dd = w["ts"].diff().dt.total_seconds().div(60)
        idx = w["lr"].abs().idxmax()
        idxg = w["gapret"].abs().idxmax()
        # rank of the max day jump against the whole year's 1-min abs returns
        yr = L.loc[L["year"] == yy, "lr"].abs()
        seam.append({"date": str(d.date()), "max_abs_ret_bps": round(float(w.loc[idx, "lr"]) * 1e4, 1),
                     "at": str(w.loc[idx, "ts"]), "max_open_vs_prev_close_bps": round(float(w.loc[idxg, "gapret"]) * 1e4, 1),
                     "gap_at": str(w.loc[idxg, "ts"]),
                     "abs_ret_quantile_in_year": round(float((yr < abs(w.loc[idx, "lr"])).mean()), 6),
                     "dup_ts_that_day": int(w["ts"].duplicated().sum()), "max_minute_step": float(dd.max()),
                     "rows_that_day": len(w)})
res["dst_seams"] = seam
# around the splice
sp = L[(L["ts"] >= "2024-09-13 05:00") & (L["ts"] < "2024-09-13 11:00")]
spd = sp["ts"].diff().dt.total_seconds().div(60)
res["splice_window"] = {"rows": len(sp), "max_step_min": float(spd.max()), "dup": int(sp["ts"].duplicated().sum()),
                        "top_abs_ret": [{"ts": str(sp.loc[i, "ts"]), "ret_bps": round(float(sp.loc[i, "lr"]) * 1e4, 1),
                                         "gap_bps": round(float(sp.loc[i, "gapret"]) * 1e4, 1)}
                                        for i in sp["lr"].abs().sort_values(ascending=False).index[:6]]}
L[["ts", "close", "volume", "lr"]].to_parquet(OUT + "long_min.parquet") if False else None
json.dump(res, open(OUT + "stats.json", "w"), indent=1, default=str)
print("done")
