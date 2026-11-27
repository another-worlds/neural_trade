"""Clock offset per year (macro-release spike), cross-correlation with Binance June 2025, seam hours,
short-horizon reversal 'skill' by period. Long-file bars after 2025-07-20 are not used here."""
import json
import numpy as np
import pandas as pd

R = "D:/Разобрать/nt/"
OUT = R + "acc_scratch/provenance/"
res = {}


def load(path):
    df = pd.read_csv(path)
    tcol = "timestamp" if "timestamp" in df.columns else "datetime"
    df["ts"] = pd.to_datetime(df[tcol].astype(str).str.replace("+00:00", "", regex=False))
    return df.drop(columns=[tcol]).set_index("ts")


L = load(R + "neural_trade/Bitcoin_BTCUSDT.csv")
L = L[L.index < "2025-07-21"]
B6 = load(R + "nt_fwd_data/BTCUSDT_1m_2025-06.csv")
B10 = load(R + "nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv")
B10 = B10[B10.index < "2026-10-01"]


def us_dst_mask(idx):
    out = np.zeros(len(idx), bool)
    y = idx.year
    for yy in np.unique(y):
        mar = pd.Timestamp(f"{yy}-03-01")
        s = mar + pd.Timedelta(days=(6 - mar.dayofweek) % 7 + 7) + pd.Timedelta(hours=7)
        nov = pd.Timestamp(f"{yy}-11-01")
        e = nov + pd.Timedelta(days=(6 - nov.dayofweek) % 7) + pd.Timedelta(hours=6)
        sel = y == yy
        out[sel] = (idx[sel] >= s) & (idx[sel] < e)
    return out


# ---- 1. clock offset from the 08:30 ET US-macro-release volume spike (12:30 UTC in US DST, 13:30 UTC otherwise)
# For a candidate offset k (file = UTC + k hours), score = mean over weekdays of log(vol at release minute /
# median vol of the surrounding +-15 minutes). Noise: the same statistic at the other 23 hours' :30 minutes.
def offset_scan(df, label):
    d = df[df.index.dayofweek < 5].copy()
    d["dst"] = us_dst_mask(d.index)
    d["mod"] = d.index.hour * 60 + d.index.minute
    d["day"] = d.index.floor("D")
    out = {}
    for st in (True, False):
        g = d[d["dst"] == st]
        if g["day"].nunique() < 15:
            continue
        piv = g.pivot_table(index="day", columns="mod", values="volume", aggfunc="sum").reindex(columns=range(1440))
        lv = np.log1p(piv.to_numpy(float) * 1e3)  # robust to zeros
        base = 12 * 60 + 30 if st else 13 * 60 + 30
        scores = {}
        for k in range(-6, 7):
            m = (base + 60 * k) % 1440
            nb = [(m + j) % 1440 for j in range(-15, 16) if abs(j) > 2]
            sc = lv[:, m] - np.nanmedian(lv[:, nb], axis=1)
            scores[k] = float(np.nanmean(sc))
        # null: every :30 minute of the day
        null = []
        for h in range(24):
            m = h * 60 + 30
            nb = [(m + j) % 1440 for j in range(-15, 16) if abs(j) > 2]
            null.append(float(np.nanmean(lv[:, m] - np.nanmedian(lv[:, nb], axis=1))))
        best = max(scores, key=scores.get)
        null = np.array(null)
        out["DST" if st else "STD"] = {"best_offset_h": best, "score": round(scores[best], 3),
                                       "null_median": round(float(np.median(null)), 3), "null_sd": round(float(null.std()), 3),
                                       "z_vs_other_half_hours": round((scores[best] - np.median(null)) / null.std(), 1),
                                       "n_weekdays": int(g["day"].nunique()),
                                       "scores": {k: round(v, 3) for k, v in scores.items()}}
    return out


periods = {f"{y}": L.loc[str(y)] for y in range(2017, 2024)}
periods["2024-01..2024-09-12"] = L.loc["2024-01-01":"2024-09-12"]
periods["2024-09-14..2025-07-20"] = L.loc["2024-09-14":"2025-07-20"]
periods["binance_2025-06"] = B6
periods["binance_2025-10..2026-09"] = B10
res["offset_scan"] = {k: offset_scan(v, k) for k, v in periods.items()}
# monthly localisation of the switch in 2024 (offset with the larger score, DST months only)
monthly = {}
for mth in pd.period_range("2024-03", "2025-07", freq="M"):
    g = L.loc[str(mth)]
    if mth == pd.Period("2024-09"):
        for lab, gg in (("2024-09a", L.loc["2024-09-01":"2024-09-12"]), ("2024-09b", L.loc["2024-09-14":"2024-09-30"])):
            o = offset_scan(gg, lab)
            monthly[lab] = {s: (v["best_offset_h"], v["z_vs_other_half_hours"]) for s, v in o.items()}
        continue
    o = offset_scan(g, str(mth))
    monthly[str(mth)] = {s: (v["best_offset_h"], v["z_vs_other_half_hours"]) for s, v in o.items()}
res["offset_monthly_2024_2025"] = monthly

# ---- 2. cross-correlation of 1-minute log returns: long file June 2025 vs Binance June 2025, lags -360..+360
def lr(s):
    return np.log(s).diff()


lj = lr(L.loc["2025-06-01":"2025-06-30 23:59"]["close"])
bj = lr(B6["close"])
j = pd.concat([lj.rename("l"), bj.rename("b")], axis=1)
xc = {}
for lag in range(-360, 361):
    s = j["b"].shift(lag)  # positive lag: long file at t vs Binance at t-lag
    m = j["l"].notna() & s.notna()
    xc[lag] = float(np.corrcoef(j["l"][m], s[m])[0, 1])
xs = pd.Series(xc)
top = xs.abs().sort_values(ascending=False).head(8)
n = int(j.dropna().shape[0])
res["xcorr_june2025"] = {"n": n, "se_iid": 1 / np.sqrt(n), "top": {int(k): round(xc[k], 4) for k in top.index},
                         "lag0": round(xc[0], 4), "lag_pm240": [round(xc[-240], 4), round(xc[240], 4)],
                         "lag_pm300": [round(xc[-300], 4), round(xc[300], 4)],
                         "max_abs_outside_pm2": round(float(xs[(xs.index.to_series().abs() > 2)].abs().max()), 4)}
pd.Series(xc).to_csv(OUT + "xcorr_june2025.csv")
# 10-minute returns correlation (less microstructure noise)
l10 = np.log(L.loc["2025-06-01":"2025-06-30 23:59"]["close"]).resample("10min").last().diff()
b10 = np.log(B6["close"]).resample("10min").last().diff()
jj = pd.concat([l10, b10], axis=1).dropna()
res["corr_10min_june2025"] = {"r": round(float(np.corrcoef(jj.iloc[:, 0], jj.iloc[:, 1])[0, 1]), 4), "n": len(jj)}
# price basis
pb = (L.loc["2025-06-01":"2025-06-30 23:59"]["close"] / B6["close"] - 1).dropna() * 1e4
res["price_basis_june2025_bps"] = {"mean": round(float(pb.mean()), 2), "median": round(float(pb.median()), 2),
                                   "p05": round(float(pb.quantile(0.05)), 2), "p95": round(float(pb.quantile(0.95)), 2),
                                   "sd": round(float(pb.std()), 2)}
res["volume_ratio_june2025"] = {"binance_sum_btc": round(float(B6["volume"].sum()), 0),
                                "long_sum": round(float(L.loc["2025-06"]["volume"].sum()), 1),
                                "ratio_binance_over_long": round(float(B6["volume"].sum() / L.loc["2025-06"]["volume"].sum()), 1)}

# ---- 3. seam hours: flat / zero volume around DST changes (file time)
seam = []
for yy in range(2017, 2025):
    mar = pd.Timestamp(f"{yy}-03-01")
    s = mar + pd.Timedelta(days=(6 - mar.dayofweek) % 7 + 7)
    nov = pd.Timestamp(f"{yy}-11-01")
    e = nov + pd.Timedelta(days=(6 - nov.dayofweek) % 7)
    for d, kind in ((s, "spring"), (e, "fall")):
        if d > pd.Timestamp("2024-09-13"):
            continue
        rows = {}
        for h in range(4, 10):
            w = L.loc[d + pd.Timedelta(hours=h): d + pd.Timedelta(hours=h, minutes=59)]
            rows[f"{h:02d}h"] = {"zero_vol": round(float((w["volume"] == 0).mean()), 2),
                                 "flat_close": round(float((w["close"].diff() == 0).mean()), 2)}
        o = L["open"]
        c = L["close"]
        gaps = {}
        for hh in ("06:00", "07:00", "08:00"):
            t = pd.Timestamp(f"{d.date()} {hh}")
            gaps[hh] = round(float(np.log(o.loc[t] / c.loc[t - pd.Timedelta(minutes=1)])) * 1e4, 1)
        seam.append({"date": str(d.date()), "kind": kind, "open_vs_prev_close_bps": gaps, "hours": rows})
res["seam_hours"] = seam
# baseline distribution of |open - prev close| for the period
g = np.log(L["open"] / L["close"].shift(1)).abs() * 1e4
res["open_vs_prev_close_abs_bps_quantiles"] = {y: {q: round(float(g.loc[str(y)].quantile(q)), 1) for q in (0.5, 0.99, 0.999, 0.9999)}
                                               for y in range(2017, 2025)}
# seam gap at the predicted minute (spring 08:00, fall 06:00 or 07:00: the larger) vs year quantile
pred = []
for s_ in seam:
    gp = abs(s_["open_vs_prev_close_bps"]["08:00"]) if s_["kind"] == "spring" else max(abs(s_["open_vs_prev_close_bps"]["06:00"]), abs(s_["open_vs_prev_close_bps"]["07:00"]))
    yy = int(s_["date"][:4])
    pred.append({"date": s_["date"], "abs_gap_bps": gp, "quantile_in_year": round(float((g.loc[str(yy)] < gp).mean()), 5)})
res["seam_gap_quantiles"] = pred
# a random-day control: the same statistic on non-seam Sundays at 08:00 (spring) or max(06:00,07:00) (fall)
ctrl = []
sundays = L.index[(L.index.dayofweek == 6) & (L.index.hour == 8) & (L.index.minute == 0) & (L.index < "2024-09-01")]
for t in sundays:
    for hh, kind in ((8, "spring"),):
        ctrl.append(abs(float(np.log(L["open"].loc[t] / L["close"].loc[t - pd.Timedelta(minutes=1)]))) * 1e4)
ctrl = np.array(ctrl)
qs = [p["quantile_in_year"] for p in pred]
res["seam_control"] = {"n_sundays_0800": len(ctrl), "share_sundays_0800_gap_above_p99_of_year": None,
                       "n_seams": len(pred), "n_seams_gap_above_year_p99": int(sum(q > 0.99 for q in qs)),
                       "n_seams_gap_above_year_p999": int(sum(q > 0.999 for q in qs)),
                       "binomial_expect_above_p99": round(0.01 * len(pred), 2)}


# ---- 4. short-horizon reversal 'skill' by period: corr(last 1-min return, next 10-min return), and
# corr(last 10-min return, next 10-min return); noise: SE over non-overlapping 10-bar blocks (n_eff = N//10)
def reversal(df):
    c = np.log(df["close"].to_numpy(float))
    r1 = np.r_[np.nan, np.diff(c)]
    f10 = np.r_[c[10:] - c[:-10], [np.nan] * 10]  # c_{t+10} - c_t
    p10 = np.r_[[np.nan] * 10, c[10:] - c[:-10]]  # c_t - c_{t-10}
    out = {}
    for lab, x in (("r1_vs_next10", r1), ("r10_vs_next10", p10)):
        m = ~np.isnan(x) & ~np.isnan(f10)
        idx = np.where(m)[0][::10]  # non-overlapping targets
        a, b = x[idx], f10[idx]
        r = float(np.corrcoef(a, b)[0, 1])
        rs = float(pd.Series(a).rank().corr(pd.Series(b).rank()))
        # sign hit rate of the contrarian rule on nonzero pairs
        nz = (a != 0) & (b != 0)
        hit = float(np.mean(np.sign(a[nz]) != np.sign(b[nz])))
        out[lab] = {"pearson": round(r, 4), "spearman": round(rs, 4), "n_eff": int(len(idx)),
                    "se": round(1 / np.sqrt(len(idx)), 4), "contrarian_hit": round(hit, 4),
                    "hit_se": round(float(np.sqrt(0.25 / nz.sum())), 4)}
    # sign reversal share for consecutive nonzero 1-min moves
    a, b = r1[1:-1], r1[2:]
    nz = (a != 0) & (b != 0) & ~np.isnan(a) & ~np.isnan(b)
    out["consec_1min_reversal_share"] = round(float(np.mean(np.sign(a[nz]) != np.sign(b[nz]))), 4)
    out["consec_1min_n"] = int(nz.sum())
    return out


rev = {}
for k, v in periods.items():
    rev[k] = reversal(v)
rev["capacity_v1_OOS_2023-01-13..03-05"] = reversal(L.loc["2023-01-13 02:42":"2023-03-05 16:16"])
rev["loss_prune_v1_OOS_2023-12-08..2024-03-02"] = reversal(L.loc["2023-12-08 14:48":"2024-03-02 07:17"])
rev["long_2025-06"] = reversal(L.loc["2025-06-01":"2025-06-30 23:59"])
rev["binance_ccxt_repo"] = reversal(load(R + "neural_trade/binance_btcusdt_1min_ccxt.csv"))
res["reversal"] = rev
json.dump(res, open(OUT + "stats2.json", "w"), indent=1, default=str)
print("done")
