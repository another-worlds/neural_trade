"""har-intervals: the network's stored conformal 90% intervals (CONFORMAL_SCALE realized_vol, D-008) against the same
split-conformal construction with a HAR scale, on acc_recheck_v1 part B (Binance BTC/USDT 1m, folds -10..-2 dev,
fold -1 test shown only). CPU only, read-only on the repo.

Pre-stated (before any result was looked at):
  primary HAR scale  = OLS of ln(|r_h| + 1e-5) (r_h = ln c[t+h] - ln c[t]) on ln RV_w (w = 15/60/240/1440 one-minute
                       bars, RV = mean squared 1-bar log return) + 24 UTC-hour dummies, fitted on the cell's TRAINING
                       block anchors; scale = exp(pred) * smear * c[t], smear = mean(exp(resid)) (Duan).
  methods            = net_rv (stored), net_har (served network delta +- q * u_har), zero_har (0 +- q * u_har),
                       zero_rv (0 +- q * u_rv; isolates the network mean), har_gauss (0 +- 1.645 * sd, sd from the
                       HAR E|r| times sqrt(pi/2); no conformal step, info only).
  sensitivity scales = har_r2usd (part B's HAR: OLS of ln(y_usd^2 + 1) + hour dummies) and har_ridge (branch
                       nt-tactical-harscale: ridge on standardised features with sin/cos time of day), both with the
                       network mean.
  conformal          = the repo's ConformalRegressor (scores |y - mu| / max(u, 1% of cal median u), quantile index
                       ceil(0.9 (N+1)) ), fitted on the SAME cal block, alpha 0.1.
  interval score     = Winkler, alpha 0.1: width + 20 (lo - y)+ + 20 (y - hi)+ ; reported in bps of c[t] per bar
                       (dollar levels differ between folds) and in $.
  verdict noise      = paired t over the 9 dev folds (8 df); share of folds; per-fold day-block bootstrap SE.
"""
import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import neural_trade  # noqa: F401  (before anything TF-related)
from neural_trade.calibration.conformal import ConformalRegressor, interval_scale
from neural_trade.experiments.scorer import load_block

OUT = Path(__file__).resolve().parent
MAIN = Path("D:/Разобрать/nt/neural_trade")
CSV = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
FOLDS = [-10, -9, -8, -7, -6, -5, -4, -3, -2, -1]
DEV = FOLDS[:-1]
H = ["h0", "h1", "h2"]
W = 59
ALPHA = 0.1
Z90 = 1.6448536269514722

df = pd.read_csv(CSV)
C = df["close"].to_numpy(float)
TS = pd.to_datetime(df["timestamp"])
HOUR = TS.dt.hour.to_numpy()
TOD = ((TS - TS.dt.normalize()).dt.total_seconds().to_numpy() / 86400.0) * 2 * np.pi
lc = np.log(C)
r1 = np.concatenate([[0.0], np.diff(lc)])


def roll_mean(x, k):
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[k - 1:] = (cs[k:] - cs[:-k]) / k
    return out


RV = {k: roll_mean(r1 ** 2, k) for k in (15, 60, 240, 1440)}
HARF = np.stack([np.log(RV[k] + 1e-12) for k in (15, 60, 240, 1440)], 1)


def design(a):
    hd = np.zeros((len(a), 24))
    hd[np.arange(len(a)), HOUR[a]] = 1.0
    return np.concatenate([HARF[a], hd], 1)


def fit_har_primary(a_t, s):
    X = design(a_t)
    r = lc[a_t + s] - lc[a_t]
    y = np.log(np.abs(r) + 1e-5)
    ok = np.all(np.isfinite(X), 1)
    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    resid = y[ok] - X[ok] @ coef
    smear = float(np.mean(np.exp(resid)))
    r2 = 1 - resid.var() / y[ok].var()
    return (lambda a: np.exp(design(a) @ coef) * smear * C[a]), {"r2_log": float(r2), "n": int(ok.sum()), "smear": smear}


def fit_har_r2usd(a_t, s):
    X = design(a_t)
    y = np.log((C[a_t + s] - C[a_t]) ** 2 + 1.0)
    ok = np.all(np.isfinite(X), 1)
    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    smear = float(np.mean(np.exp(y[ok] - X[ok] @ coef)))
    return lambda a: np.sqrt(np.exp(design(a) @ coef) * smear)


def fit_har_ridge(a_t, s):
    def feats(a):
        return np.column_stack([HARF[a], np.sin(TOD[a]), np.cos(TOD[a])])
    X = feats(a_t)
    y = np.log(np.abs(lc[a_t + s] - lc[a_t]) + 1e-5)
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = np.clip((X - mu) / sd, -5, 5)
    yb = y.mean()
    coef = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1]), Z.T @ (y - yb))
    lo_y, hi_y = y.min() - 1, y.max() + 1
    c = float(np.mean(np.abs(lc[a_t + s] - lc[a_t]) / np.exp(np.clip(Z @ coef + yb, lo_y, hi_y))))

    def f(a):
        Za = np.clip((feats(a) - mu) / sd, -5, 5)
        return np.exp(np.clip(Za @ coef + yb, lo_y, hi_y)) * c * C[a]
    return f


def conformal(y_c, mu_c, u_c, mu_o, u_o):
    cr = ConformalRegressor().fit(y_c, mu_c, scale=u_c)
    return cr.predict_interval(mu_o, alpha=ALPHA, scale=u_o)


def winkler(y, lo, hi):
    return (hi - lo) + (2 / ALPHA) * np.clip(lo - y, 0, None) + (2 / ALPHA) * np.clip(y - hi, 0, None)


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m, sd = x.mean(), x.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return {"mean": float(m), "lo": float(m - half), "hi": float(m + half), "sd": float(sd), "n": n,
            "p": float(2 * stats.t.sf(abs(m) / (sd / math.sqrt(n)), n - 1)) if sd > 0 else None}


def day_boot_se(d, n_rep=300, block=1440, seed=0):
    """SE of mean(d) by a moving-block-free day-block bootstrap (non-overlapping blocks of `block` bars)."""
    rng = np.random.default_rng(seed)
    nb = len(d) // block
    if nb < 3:
        return float("nan")
    bm = np.array([d[i * block:(i + 1) * block].mean() for i in range(nb)])
    reps = [bm[rng.integers(0, nb, nb)].mean() for _ in range(n_rep)]
    return float(np.std(reps, ddof=1))


def cell_dir(fold):
    d = [x for x in glob.glob(str(MAIN / "runs/scenarios/acc_recheck_binance" / f"*control__f{fold}__s0*"))
         if (Path(x) / "result.json").exists()]
    return Path(d[0])


METHODS = ["net_rv", "net_har", "zero_har", "zero_rv", "har_gauss", "net_har_r2usd", "net_har_ridge"]


def analyse(fold):
    d = cell_dir(fold)
    meta = json.load(open(d / "meta.json"))
    res = json.load(open(d / "result.json"))
    S = res["scores"]
    b = meta["blocks"]
    fo, _, xo = load_block(d / "predictions_oos.npz")
    fc, _, xc = load_block(d / "predictions_cal.npz")
    a_o = np.asarray(xo["anchor_bar"], int)
    a_c = np.asarray(xc["anchor_bar"], int)
    a_t = b["train"]["start"] + W + np.arange(b["train"]["n"])
    steps = [int(x) for x in fo.horizon_steps]
    chk = {"close_match_oos": float(np.max(np.abs(C[a_o] - fo.last_close))),
           "close_match_cal": float(np.max(np.abs(C[a_c] - fc.last_close))),
           "y_match_oos": float(max(np.max(np.abs(C[a_o + s] - C[a_o] - fo.y[:, i])) for i, s in enumerate(steps))),
           "oos_first": str(TS[a_o[0]]), "cal_first": str(TS[a_c[0]]), "train_last_target": str(TS[a_t[-1] + max(steps)]),
           "cal_first_window_start": str(TS[a_c[0] - W])}
    out = {"fold": fold, "run_id": res["run_id"], "check": chk, "h": {}, "n_oos": len(a_o), "n_cal": len(a_c)}
    # raw close windows (60 bars ending at the anchor), as data.processor._raw_close
    idx_o = a_o[:, None] + np.arange(-W, 1)[None, :]
    idx_c = a_c[:, None] + np.arange(-W, 1)[None, :]
    urv_o = interval_scale("realized_vol", windows=C[idx_o], horizon_steps=steps)
    urv_c = interval_scale("realized_vol", windows=C[idx_c], horizon_steps=steps)
    rv60_o = RV[60][a_o]
    for i, h in enumerate(H):
        s = steps[i]
        y_o, y_c = fo.y[:, i], fc.y[:, i]
        mu_o, mu_c = np.asarray(fo.delta[h], float), np.asarray(fc.delta[h], float)
        lo_st, hi_st = (np.asarray(v, float) for v in fo.intervals[h])
        # reconstruction of the stored interval
        lo_rc, hi_rc = conformal(y_c, mu_c, urv_c[h], mu_o, urv_o[h])
        rec = float(max(np.max(np.abs(lo_rc - lo_st)), np.max(np.abs(hi_rc - hi_st))))
        har, har_info = fit_har_primary(a_t, s)
        uh_o, uh_c = har(a_o), har(a_c)
        r2u, rdg = fit_har_r2usd(a_t, s), fit_har_ridge(a_t, s)
        iv = {"net_rv": (lo_st, hi_st),
              "net_har": conformal(y_c, mu_c, uh_c, mu_o, uh_o),
              "zero_har": conformal(y_c, 0 * mu_c, uh_c, 0 * mu_o, uh_o),
              "zero_rv": conformal(y_c, 0 * mu_c, urv_c[h], 0 * mu_o, urv_o[h]),
              "har_gauss": (-Z90 * math.sqrt(math.pi / 2) * uh_o, Z90 * math.sqrt(math.pi / 2) * uh_o),
              "net_har_r2usd": conformal(y_c, mu_c, r2u(a_c), mu_o, r2u(a_o)),
              "net_har_ridge": conformal(y_c, mu_c, rdg(a_c), mu_o, rdg(a_o))}
        bps = 1e4 / fo.last_close
        terc = np.quantile(rv60_o, [1 / 3, 2 / 3])
        tq = np.digitize(rv60_o, terc)
        r = {"recon_max_abs_usd": rec,
             "mu_zero_share": float(np.mean(mu_o == 0)), "mu_sd_bps": float(np.std(mu_o * bps)),
             "har": har_info, "n_eff": len(y_o) // s,
             "stored_coverage90": S[f"{h}/variance/coverage90"], "stored_width90": S[f"{h}/variance/width90"],
             "spearman_u_absy": {"rv": float(stats.spearmanr(urv_o[h], np.abs(y_o)).correlation),
                                 "har": float(stats.spearmanr(uh_o, np.abs(y_o)).correlation)},
             "m": {}}
        is_net_bps = winkler(y_o, *iv["net_rv"]) * bps
        for mname, (lo, hi) in iv.items():
            wk = winkler(y_o, lo, hi)
            cov = (y_o >= lo) & (y_o <= hi)
            mm = {"coverage": float(cov.mean()), "width_usd": float(np.mean(hi - lo)), "width_bps": float(np.mean((hi - lo) * bps)),
                  "is_usd": float(wk.mean()), "is_bps": float(np.mean(wk * bps)),
                  "cov_by_rv_tercile": [float(cov[tq == k].mean()) for k in range(3)]}
            if mname != "net_rv":
                dd = wk * bps - is_net_bps
                mm["d_is_bps_boot_se"] = day_boot_se(dd)
            r["m"][mname] = mm
        r["stored_match"] = {"coverage": abs(r["m"]["net_rv"]["coverage"] - r["stored_coverage90"]),
                             "width": abs(r["m"]["net_rv"]["width_usd"] - r["stored_width90"])}
        out["h"][h] = r
    return out


def main():
    cells = {f: analyse(f) for f in FOLDS}
    summ = {"cells": cells, "agg_dev": {}, "paired_dev": {}, "test_fold": {}}
    for h in H:
        for m in METHODS:
            for k in ("coverage", "width_bps", "is_bps", "width_usd", "is_usd"):
                summ["agg_dev"][f"{h}/{m}/{k}"] = tci([cells[f]["h"][h]["m"][m][k] for f in DEV])
            summ["agg_dev"][f"{h}/{m}/cov_by_rv_tercile"] = [float(np.mean([cells[f]["h"][h]["m"][m]["cov_by_rv_tercile"][k] for f in DEV])) for k in range(3)]
            if m == "net_rv":
                continue
            base = "net_rv"
            for k in ("is_bps", "width_bps", "coverage", "is_usd"):
                summ["paired_dev"][f"{h}/{m} - {base}/{k}"] = tci([cells[f]["h"][h]["m"][m][k] - cells[f]["h"][h]["m"][base][k] for f in DEV])
            rel = [cells[f]["h"][h]["m"][m]["is_bps"] / cells[f]["h"][h]["m"][base]["is_bps"] - 1 for f in DEV]
            summ["paired_dev"][f"{h}/{m} - {base}/is_rel"] = tci(rel)
            summ["paired_dev"][f"{h}/{m} - {base}/share_folds_better"] = float(np.mean(np.array(rel) < 0))
            summ["paired_dev"][f"{h}/{m} - {base}/median_boot_se_bps"] = float(np.median([cells[f]["h"][h]["m"][m]["d_is_bps_boot_se"] for f in DEV]))
        # extra pairs: net_har vs zero_har (does the network mean help under HAR), zero_rv vs net_rv
        for a, bb in (("net_har", "zero_har"), ("zero_rv", "net_rv"), ("zero_har", "zero_rv")):
            rel = [cells[f]["h"][h]["m"][a]["is_bps"] / cells[f]["h"][h]["m"][bb]["is_bps"] - 1 for f in DEV]
            summ["paired_dev"][f"{h}/{a} - {bb}/is_rel"] = tci(rel)
            summ["paired_dev"][f"{h}/{a} - {bb}/is_bps"] = tci([cells[f]["h"][h]["m"][a]["is_bps"] - cells[f]["h"][h]["m"][bb]["is_bps"] for f in DEV])
            summ["paired_dev"][f"{h}/{a} - {bb}/share_folds_better"] = float(np.mean(np.array(rel) < 0))
        t = cells[-1]["h"][h]["m"]
        summ["test_fold"][h] = {m: {k: t[m][k] for k in ("coverage", "width_bps", "is_bps")} for m in METHODS}
        summ["test_fold"][h]["net_har_rel"] = t["net_har"]["is_bps"] / t["net_rv"]["is_bps"] - 1
        summ["test_fold"][h]["zero_har_rel"] = t["zero_har"]["is_bps"] / t["net_rv"]["is_bps"] - 1
    summ["checks"] = {f: {"check": cells[f]["check"], **{h: {"recon": cells[f]["h"][h]["recon_max_abs_usd"],
                                                           "stored_match": cells[f]["h"][h]["stored_match"]} for h in H}} for f in FOLDS}
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1, default=str)
    L = []
    L.append("Checks: max |recon - stored interval| ($), |coverage - result.json|, |width - result.json|")
    for f in FOLDS:
        L.append(f"  fold {f:>3}: " + "  ".join(f"{h} recon {cells[f]['h'][h]['recon_max_abs_usd']:.2e} cov {cells[f]['h'][h]['stored_match']['coverage']:.1e} wid {cells[f]['h'][h]['stored_match']['width']:.1e}" for h in H)
                 + f"  close {cells[f]['check']['close_match_oos']:.1e} y {cells[f]['check']['y_match_oos']:.1e}")
    L.append("")
    L.append("Dev folds -10..-2 (n=9), mean [95% t]: coverage | width bps | interval score bps")
    for h in H:
        for m in METHODS:
            a = summ["agg_dev"]
            L.append(f"  {h} {m:14s} cov {a[f'{h}/{m}/coverage']['mean']:.4f} [{a[f'{h}/{m}/coverage']['lo']:.4f},{a[f'{h}/{m}/coverage']['hi']:.4f}]"
                     f"  width {a[f'{h}/{m}/width_bps']['mean']:7.3f}  IS {a[f'{h}/{m}/is_bps']['mean']:7.3f}  IS$ {a[f'{h}/{m}/is_usd']['mean']:8.2f}"
                     f"  cov by rv tercile " + "/".join(f"{x:.3f}" for x in a[f'{h}/{m}/cov_by_rv_tercile']))
    L.append("")
    L.append("Paired over dev folds (8 df): mean [95% t], share of folds better")
    for k, v in summ["paired_dev"].items():
        if isinstance(v, dict):
            L.append(f"  {k:48s} {v['mean']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}] p={v['p']:.3g}" if v.get('p') is not None else f"  {k:48s} {v['mean']:+.5f}")
        else:
            L.append(f"  {k:48s} {v:.3f}")
    L.append("")
    L.append("Test fold -1 (shown only):")
    for h in H:
        L.append(f"  {h}: " + json.dumps(summ["test_fold"][h]))
    L.append("")
    L.append("HAR primary fit (train block) R^2 of ln|r|, Spearman(u,|y|) rv vs har, per dev fold:")
    for f in FOLDS:
        L.append(f"  fold {f:>3}: " + "  ".join(f"{h} R2 {cells[f]['h'][h]['har']['r2_log']:.3f} sp rv {cells[f]['h'][h]['spearman_u_absy']['rv']:.3f} har {cells[f]['h'][h]['spearman_u_absy']['har']:.3f} mu0 {cells[f]['h'][h]['mu_zero_share']:.2f}" for h in H))
    L.append("")
    L.append("Per fold relative IS (net_har / net_rv - 1), h0/h1/h2:")
    for f in FOLDS:
        L.append(f"  fold {f:>3}: " + " / ".join(f"{cells[f]['h'][h]['m']['net_har']['is_bps'] / cells[f]['h'][h]['m']['net_rv']['is_bps'] - 1:+.4f} (boot se {cells[f]['h'][h]['m']['net_har']['d_is_bps_boot_se']:.3f} bps)" for h in H))
    (OUT / "report.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
