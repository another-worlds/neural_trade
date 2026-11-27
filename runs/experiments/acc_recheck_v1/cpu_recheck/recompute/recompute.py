"""Independent recompute of stored network predictions vs baselines on the same blocks.

Usage: python recompute.py <out_json> <cell_dir> [<cell_dir> ...]
Reads arrays with neural_trade.experiments.scorer.load_block only; all metrics computed here.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import neural_trade  # noqa: F401  (CUDA path; before anything TF)
from neural_trade.experiments.scorer import load_block

from scipy.special import ndtr
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path("D:/Разобрать/nt/neural_trade")
PROTECTED = pd.Timestamp("2025-07-20")
BOOT_REPS = 300
BOOT_BLOCK = 80
_DATA = {}


def load_data(path_str):
    p = Path(path_str)
    if not p.is_absolute():
        p = REPO / p.name
    else:
        p = REPO / p.name   # moved project: same file name in the repo
    key = str(p)
    if key in _DATA:
        return _DATA[key]
    df = pd.read_csv(p)
    tcol = "timestamp" if "timestamp" in df.columns else "datetime"
    df["ts"] = pd.to_datetime(df[tcol], utc=True).dt.tz_localize(None)
    df = df.sort_values("ts").drop_duplicates("ts").dropna(subset=["close"]).reset_index(drop=True)
    d = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
    d["ts"] = df["ts"].to_numpy()
    d["feat"] = features(d)
    _DATA[key] = d
    return d


def features(d):
    c = pd.Series(d["close"])
    h, lo, v = pd.Series(d["high"]), pd.Series(d["low"]), pd.Series(d["volume"])
    lc = np.log(c)
    r1 = lc.diff()
    F = {}
    for k in (1, 5, 15, 30, 59):
        F[f"r{k}"] = lc - lc.shift(k)
    g, l_ = r1.clip(lower=0), (-r1).clip(lower=0)
    ag, al = g.rolling(14).mean(), l_.rolling(14).mean()
    F["rsi14"] = 100 * ag / (ag + al + 1e-12)
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    F["bb_z20"] = (c - m20) / (s20 + 1e-9)
    F["dist_ma60"] = np.log(c / c.rolling(60).mean())
    F["rv15"] = r1.rolling(15).std()
    F["rv59"] = r1.rolling(59).std()
    F["range15"] = np.log(h.rolling(15).max() / lo.rolling(15).min())
    F["range60"] = np.log(h.rolling(60).max() / lo.rolling(60).min())
    lv = np.log1p(v)
    F["volz60"] = (lv - lv.rolling(60).mean()) / (lv.rolling(60).std() + 1e-9)
    # HAR inputs: realised variances (bps^2) over 5/15/59 bars and the 60-bar range
    r2 = (r1 * 1e4) ** 2
    H = {}
    for k in (5, 15, 59):
        H[f"lrv{k}"] = np.log(r2.rolling(k).mean() + 1e-2)
    H["lrange60"] = np.log((F["range60"] * 1e4) ** 2 + 1e-2)
    return {"lr13": pd.DataFrame(F).to_numpy(float), "har": pd.DataFrame(H).to_numpy(float)}


def lag_features(Xw, lags=(1, 5, 10, 15, 20, 30, 59)):
    """Same as neural_trade.evaluation.baselines.lag_features (re-implemented)."""
    logx = np.log(np.maximum(Xw.astype(float), 1e-12))
    last = logx[:, -1]
    f = [last - logx[:, -1 - min(k, Xw.shape[1] - 1)] for k in lags]
    f.append(np.std(np.diff(logx, axis=1), axis=1))
    return np.stack(f, axis=1)


def gcrps(y, mu, s):
    s = np.maximum(s, 1e-12)
    z = (y - mu) / s
    return s * (z * (2 * ndtr(z) - 1) + 2 * np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))


def auc(t, p):
    if len(np.unique(t)) < 2:
        return float("nan")
    return float(roc_auc_score(t, p))


def bce(t, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))


def sp(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    return float(spearmanr(a, b).correlation)


def block_boot_idx(n, rng, block=BOOT_BLOCK):
    nb = int(math.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=nb)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]


def labels(y, lc, db):
    ret = y / (lc + 1e-12)
    return (ret > db / 1e4).astype(float), np.abs(ret) > db / 1e4


def fit_logreg(F, lab, mask):
    sc = StandardScaler().fit(F)
    m = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(F)[mask], lab[mask])
    return lambda G: m.predict_proba(sc.transform(G))[:, 1]


def cell(cdir):
    cdir = Path(cdir)
    meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    res = json.loads((cdir / "result.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((cdir / "config.yaml").read_text(encoding="utf-8"))
    sc = res.get("scores", {})
    db = float(cfg.get("DIR_DEADBAND_BPS", 5.0))
    eng = meta.get("engine", {})
    blocks = meta["blocks"]
    test_last = pd.Timestamp(blocks["test"]["last_timestamp"]).tz_localize(None) if "+" not in blocks["test"]["last_timestamp"] \
        else pd.Timestamp(blocks["test"]["last_timestamp"]).tz_convert(None)
    dpath = meta["dataset"]["path"]
    if "Bitcoin_BTCUSDT" in dpath and test_last > PROTECTED:
        return {"cell": cdir.name, "skipped": f"test block ends {test_last} (protected span)"}
    D = load_data(dpath)
    close, feat = D["close"], D["feat"]
    fo, _, xo = load_block(cdir / "predictions_oos.npz")
    fc, _, xc = load_block(cdir / "predictions_cal.npz")
    a_oos = np.asarray(xo["anchor_bar"], int)
    a_cal = np.asarray(xc["anchor_bar"], int)
    off = int(a_oos[0] - xo["sequence_index"][0])
    off_cal = int(a_cal[0] - xc["sequence_index"][0])
    contiguous = bool(np.all(a_oos - np.asarray(xo["sequence_index"], int) == off) and off == off_cal)
    a_tr = off + np.arange(blocks["train"]["start"], blocks["train"]["stop"])
    hs = [int(h) for h in fo.horizon_steps]
    H = list(fo.horizons)
    out = {"cell": cdir.name, "scenario": eng.get("scenario"), "variant": eng.get("variant"),
           "fold": blocks.get("fold"), "seed": meta.get("seed"), "deadband_bps": db,
           "n_oos": len(fo), "n_cal": len(fc), "n_train": len(a_tr), "contiguous_anchor_map": contiguous,
           "test_span": [blocks["test"]["first_timestamp"], blocks["test"]["last_timestamp"]]}
    # integrity checks
    lc_ok = float(np.max(np.abs(close[a_oos] - fo.last_close)))
    y_re = np.stack([close[a_oos + h] - close[a_oos] for h in hs], 1)
    tr_ts = [str(pd.Timestamp(D["ts"][a_tr[0]])), str(pd.Timestamp(D["ts"][a_tr[-1]]))]
    out["check"] = {"max_abs_lastclose_diff": lc_ok, "max_abs_y_diff": float(np.max(np.abs(y_re - fo.y[:, :len(hs)]))),
                    "train_ts_rebuilt": tr_ts,
                    "train_ts_meta": [blocks["train"]["first_timestamp"], blocks["train"]["last_timestamp"]]}
    # training targets / windows
    y_tr = np.stack([close[a_tr + h] - close[a_tr] for h in hs], 1).astype(np.float32).astype(float)
    lc_tr = close[a_tr].astype(np.float32).astype(float)
    close32 = close.astype(np.float32)
    win = np.arange(-59, 1)
    Xtr = close32[a_tr[:, None] + win]
    Xte = close32[a_oos[:, None] + win]
    LFtr, LFte = lag_features(Xtr), lag_features(Xte)
    F13tr, F13te = feat["lr13"][a_tr], feat["lr13"][a_oos]
    HRtr, HRte = feat["har"][a_tr], feat["har"][a_oos]
    rng = np.random.default_rng(12345)
    boots = [block_boot_idx(len(fo), rng) for _ in range(BOOT_REPS)]
    out["h"] = {}
    for i, h in enumerate(H):
        y = fo.y[:, i]
        lc = fo.last_close
        lab, msk = labels(y, lc, db)
        labc, mskc = labels(fc.y[:, i], fc.last_close, db)
        labt, mskt = labels(y_tr[:, i], lc_tr, db)
        p_raw = np.asarray(fo.direction_prob[h], float)
        p_cal = np.asarray(fo.prob(h), float)
        base_cal = float(labc[mskc].mean())
        base_tr = float(labt[mskt].mean())
        # baselines
        p_lag = fit_logreg(LFtr, labt, mskt)(LFte)
        p_13 = fit_logreg(F13tr, labt, mskt)(F13te)
        t, m = lab[msk], msk
        r = {"n_masked": int(msk.sum()), "n_eff": len(fo) // hs[i], "n_eff_masked": int(msk.sum()) // hs[i],
             "true_up_rate": float(t.mean()), "base_cal": base_cal, "base_train": base_tr}
        r["auc_raw"] = auc(t, p_raw[m])
        r["auc_cal"] = auc(t, p_cal[m])
        r["auc_logreg_lags"] = auc(t, p_lag[m])
        r["auc_lr13"] = auc(t, p_13[m])
        for nm, p in (("cal", p_cal), ("raw", p_raw), ("logreg_lags", p_lag), ("lr13", p_13)):
            r[f"brier_{nm}"] = float(np.mean((t - p[m]) ** 2))
            r[f"bce_{nm}"] = bce(t, p[m])
        r["brier_const05"] = 0.25
        r["brier_constcal"] = float(np.mean((t - base_cal) ** 2))
        r["bce_constcal"] = bce(t, np.full(t.shape, base_cal))
        r["bce_const05"] = math.log(2)
        # sign hits
        draw = np.asarray(fo.meta["delta_raw"][h], float) if "delta_raw" in fo.meta else None
        dsv = np.asarray(fo.delta[h], float)
        if draw is not None:
            r["hit_raw_delta"] = float(np.mean((draw[m] > 0) == (t > 0.5)))
        nz = m & (dsv != 0)
        r["served_nonzero_share"] = float(np.mean(dsv != 0))
        r["hit_served_delta"] = float(np.mean((dsv[nz] > 0) == (lab[nz] > 0.5))) if nz.sum() > 0 else None
        r["hit_cal_prob"] = float(np.mean((p_cal[m] > 0.5) == (t > 0.5)))
        r["hit_lr13"] = float(np.mean((p_13[m] > 0.5) == (t > 0.5)))
        # variance
        sig = fo.sigma(h)
        var = sig ** 2
        y2 = y ** 2
        err2 = (y - dsv) ** 2
        r["sp_var_y2"] = sp(var, y2)          # == spearman with |y| (monotone)
        r["sp_var_err2"] = sp(var, err2)
        # HAR: Poisson (log link) regression of y^2 in bps^2 on log RV / range, training block only
        ytr_bps2 = (y_tr[:, i] / lc_tr * 1e4) ** 2
        okt = np.all(np.isfinite(HRtr), 1)
        hsc = StandardScaler().fit(HRtr[okt])
        pr = PoissonRegressor(alpha=0.0, max_iter=1000).fit(hsc.transform(HRtr[okt]), ytr_bps2[okt])
        var_har = pr.predict(hsc.transform(HRte)) * (lc / 1e4) ** 2
        r["sp_harvar_y2"] = sp(var_har, y2)
        r["sp_harvar_err2"] = sp(var_har, err2)
        mu_tr, sd_tr = float(y_tr[:, i].mean()), float(y_tr[:, i].std())
        mu_c, sd_c = float(fc.y[:, i].mean()), float(fc.y[:, i].std())
        crps_net = gcrps(y, dsv, sig)
        crps_net0 = gcrps(y, 0.0, sig)
        crps_har = gcrps(y, 0.0, np.sqrt(var_har))
        crps_clim = gcrps(y, mu_tr, sd_tr)
        crps_climc = gcrps(y, mu_c, sd_c)
        r["crps_net"] = float(crps_net.mean())
        r["crps_net_mu0"] = float(crps_net0.mean())
        r["crps_har"] = float(crps_har.mean())
        r["crps_clim_train"] = float(crps_clim.mean())
        r["crps_clim_cal"] = float(crps_climc.mean())
        r["crpss_net_vs_clim_train"] = 1 - r["crps_net"] / r["crps_clim_train"]
        r["crpss_net_vs_clim_cal"] = 1 - r["crps_net"] / r["crps_clim_cal"]
        r["crpss_har_vs_clim_train"] = 1 - r["crps_har"] / r["crps_clim_train"]
        r["qlike_net"] = float(np.mean(np.log(var) + y2 / var))
        r["qlike_har"] = float(np.mean(np.log(var_har) + y2 / var_har))
        if fo.intervals and h in fo.intervals:
            lo_, hi_ = fo.intervals[h]
            r["coverage_net_interval"] = float(np.mean((y >= lo_) & (y <= hi_)))
        r["coverage_net_gauss90"] = float(np.mean(np.abs(y - dsv) <= 1.6449 * sig))
        r["coverage_har_gauss90"] = float(np.mean(np.abs(y) <= 1.6449 * np.sqrt(var_har)))
        # block bootstrap (block 80) of key network-minus-baseline differences
        def auc_m(idx, p):
            mm = msk[idx]
            return auc(lab[idx][mm], p[idx][mm])
        bd = {"auc_cal": [], "auc_cal-auc_lr13": [], "auc_cal-auc_logreg_lags": [], "auc_lr13": [],
              "brier_cal-brier_constcal": [], "crps_net-crps_har": [], "sp_var_y2-sp_harvar_y2": []}
        for idx in boots:
            a_c, a_13, a_lg = auc_m(idx, p_cal), auc_m(idx, p_13), auc_m(idx, p_lag)
            mm = msk[idx]
            tt = lab[idx][mm]
            bd["auc_cal"].append(a_c)
            bd["auc_lr13"].append(a_13)
            bd["auc_cal-auc_lr13"].append(a_c - a_13)
            bd["auc_cal-auc_logreg_lags"].append(a_c - a_lg)
            bd["brier_cal-brier_constcal"].append(np.mean((tt - p_cal[idx][mm]) ** 2) - np.mean((tt - base_cal) ** 2))
            bd["crps_net-crps_har"].append(crps_net[idx].mean() - crps_har[idx].mean())
            bd["sp_var_y2-sp_harvar_y2"].append(sp(var[idx], y2[idx]) - sp(var_har[idx], y2[idx]))
        r["boot_se"] = {k: float(np.nanstd(v)) for k, v in bd.items()}
        r["boot_ci95"] = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in bd.items()}
        # stored scorer numbers
        st = {"auc_cal": sc.get(f"{h}/direction/auc"), "brier_cal": sc.get(f"{h}/direction/brier"),
              "n_masked": sc.get(f"{h}/direction/n_masked"), "crps_net": sc.get(f"{h}/variance/crps"),
              "crpss_net_vs_clim_train": sc.get(f"{h}/variance/crpss"),
              "coverage_net_interval": sc.get(f"{h}/variance/coverage90"),
              "sp_var_err2": sc.get(f"{h}/variance/corr_var_err2_spearman"),
              "auc_logreg_lags": sc.get(f"baseline/logreg_lags/{h}/direction/auc"),
              "brier_logreg_lags": sc.get(f"baseline/logreg_lags/{h}/direction/brier"),
              "crps_clim_train": sc.get(f"baseline/const_var/{h}/variance/crps")}
        r["stored"] = st
        r["absdiff_vs_stored"] = {k: (abs(r[k] - v) if (v is not None and r.get(k) is not None) else None)
                                  for k, v in st.items()}
        out["h"][h] = r
    return out


def main():
    outp = Path(sys.argv[1])
    rows = []
    for c in sys.argv[2:]:
        t0 = time.time()
        try:
            rows.append(cell(c))
        except Exception as e:  # report, keep going
            import traceback
            rows.append({"cell": Path(c).name, "error": repr(e), "tb": traceback.format_exc()})
        print(f"{Path(c).name}: {time.time() - t0:.1f}s", flush=True)
        outp.write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
