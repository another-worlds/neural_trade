"""acc_recheck_v1 parts H1 and H2: pre-registered secondaries (CPU only), paired over folds -10..-2 (t interval, 8 df).
Usage: PYTHONPATH=D:/Разобрать/nt/nt_exp_acc_h/src CUDA_VISIBLE_DEVICES=-1 python analyze_h.py [--selftest]
Writes summary_h.json next to this file. Arms: H1 no_skip, chan_norm; H2 var_context; control = part B's control cells.
Definitions (fixed here, before any H result was read):
 - AUC/Brier: the scorer's masked direction labels (5 bps deadband), on the scorer's P(up) (calibrated if stored).
 - lr13: logistic regression (C=1, standardised) on 13 scale-free last-bar features (baselines.py IND_COLS definition of
   the lead's cpu_recheck/binance-baselines), fitted on the cell's training anchors with the scorer's masked labels.
 - logreg_lags: the scorer's own baseline number in result.json (baseline/logreg_lags/hX/direction/auc).
 - rv_gauss: Gaussian, mean 0, sigma = k * rv60 * sqrt(h) * price (rv60 = sqrt of the mean squared 1-bar log return over
   the trailing 60 bars up to the decision bar; price = last close); k = argmin of mean CRPS on the CAL block (golden section).
 - CRPSS vs rv_gauss = 1 - CRPS_net / CRPS_rv_gauss on the OOS block (net CRPS with the served delta and net sigma).
 - HAR: OLS on the cal block of log future RV over h bars on [1, log mean r^2 over 15/60/240/1440 bars, UTC hour dummies];
   Spearman of the HAR forecast with |move| on OOS.
 - QLIKE: mean(log s2 + e2 / s2), s2 = sigma^2 of the net, e2 = (y - served delta)^2.
"""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from neural_trade.evaluation.report import gaussian_crps
from neural_trade.experiments.scorer import load_block
from neural_trade.metrics.direction_labels import direction_labels_np

HERE = Path(__file__).resolve().parent
MAIN = Path("D:/Разобрать/nt/neural_trade")
CSV = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
FOLDS = list(range(-10, -1))
H = ["h0", "h1", "h2"]
STEPS = {"h0": 10, "h1": 15, "h2": 20}
DEADBAND = 5.0
EPS = 1e-10
ARMS = {"no_skip": ("acc_recheck_h1", "no_skip"), "chan_norm": ("acc_recheck_h1", "chan_norm"),
        "var_context": ("acc_recheck_h2", "var_context")}

# ---------------------------------------------------------------- market series
df = pd.read_csv(CSV)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp", kind="stable").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
TS = df["timestamp"]
HOUR = TS.dt.hour.to_numpy()
O, Hi, Lo, C, V = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
LC = np.log(C)
R = np.r_[0.0, np.diff(LC)]
S = np.cumsum(R ** 2)


def trail_ms(a, W):
    """mean squared 1-bar log return over the W returns ending at bar a."""
    return (S[a] - S[a - W]) / W


def fut_rv(a, h):
    return S[a + h] - S[a]


def ind_features():
    c = pd.Series(C)
    lc = pd.Series(LC)
    r1 = lc.diff()
    F = pd.DataFrame(index=c.index)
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
    F["lrv15"] = 0.5 * np.log(r2.rolling(15).mean() + EPS)
    F["lrv60"] = 0.5 * np.log(r2.rolling(60).mean() + EPS)
    F["lrange"] = np.log1p(np.log(pd.Series(Hi) / pd.Series(Lo)) * 1e4)
    lv = np.log(pd.Series(V) + 0.01)
    F["volz"] = (lv - lv.rolling(60).mean()) / (lv.rolling(60).std() + 1e-6)
    F["hsin"] = np.sin(2 * np.pi * HOUR / 24)
    F["hcos"] = np.cos(2 * np.pi * HOUR / 24)
    return F.to_numpy()


IND = ind_features()

# ---------------------------------------------------------------- cell loading
def find_cell(scn, conf, fold):
    d = glob.glob(str(MAIN / "runs/scenarios" / scn / f"*{conf}__f{fold}__s0*"))
    d = [x for x in d if (Path(x) / "result.json").exists()]
    return Path(d[0]) if d else None


def load_cell(d):
    f, bars, extra = load_block(d / "predictions_oos.npz")
    fc, _, extrac = load_block(d / "predictions_cal.npz")
    res = json.load(open(d / "result.json"))
    meta = json.load(open(d / "meta.json"))
    return dict(f=f, extra=extra, fc=fc, extrac=extrac, res=res, meta=meta, dir=d)


def p_up(f, h):
    return f.prob(h, calibrated=True)


def lab_mask(f, i, h):
    return direction_labels_np(f.y, f.last_close, DEADBAND)[h]


def auc(lab, mask, p):
    return float(roc_auc_score(lab[mask] > 0.5, p[mask]))


def brier(lab, mask, p):
    return float(np.mean((p[mask] - lab[mask]) ** 2))


def bce(lab, mask, p):
    p = np.clip(p[mask], 1e-7, 1 - 1e-7)
    t = lab[mask]
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))


def train_anchors(cell):
    a_oos = cell["extra"]["anchor_bar"].astype(np.int64)
    te = cell["meta"]["blocks"]["test"]
    off = int(a_oos[0]) - int(te["start"])  # anchor = block index + off (the window length - 1)
    tr = cell["meta"]["blocks"]["train"]
    a = np.arange(tr["start"], tr["stop"], dtype=np.int64) + off
    assert str(TS[a[0]])[:16].replace(" ", "T") == tr["first_timestamp"][:16], (TS[a[0]], tr["first_timestamp"])
    assert str(TS[a[-1]])[:16].replace(" ", "T") == tr["last_timestamp"][:16], (TS[a[-1]], tr["last_timestamp"])
    assert int(a_oos[-1]) - int(te["stop"]) + 1 == off
    return a


def lr13_auc(cell):
    """lr13 at every horizon: AUC on the cell's OOS block, fitted on its training anchors."""
    a_tr = train_anchors(cell)
    a_oos = cell["extra"]["anchor_bar"].astype(np.int64)
    assert np.allclose(C[a_oos], cell["f"].last_close, rtol=1e-6)
    ytr = np.stack([C[a_tr + STEPS[h]] - C[a_tr] for h in H], 1)
    labs = direction_labels_np(ytr, C[a_tr], DEADBAND)
    Xtr, Xte = IND[a_tr], IND[a_oos]
    ok_tr = np.isfinite(Xtr).all(1)
    out = {}
    sc = StandardScaler().fit(Xtr[ok_tr])
    for i, h in enumerate(H):
        lab, mask = labs[h]
        m = mask & ok_tr
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(Xtr[m]), lab[m] > 0.5)
        p = clf.predict_proba(np.nan_to_num(sc.transform(Xte)))[:, 1]
        labo, masko = lab_mask(cell["f"], i, h)
        out[h] = auc(labo, masko, p)
    return out


def fit_k(cell):
    """k of rv_gauss per horizon, on the cal block only."""
    fc = cell["fc"]
    a = cell["extrac"]["anchor_bar"].astype(np.int64)
    ks = {}
    for i, h in enumerate(H):
        y = fc.y[:, i]
        base = np.sqrt(trail_ms(a, 60)) * math.sqrt(STEPS[h]) * fc.last_close

        def loss(k):
            return float(np.mean(gaussian_crps(y, np.zeros_like(y), np.maximum(k * base, 1e-9))))

        ks[h] = minimize_scalar(loss, bounds=(0.05, 20), method="bounded").x
    return ks


def har_design(a):
    X = np.stack([np.log(trail_ms(a, W) + EPS) for W in (15, 60, 240, 1440)], 1)
    Hd = np.zeros((len(a), 23))
    hh = HOUR[a]
    for k in range(1, 24):
        Hd[:, k - 1] = hh == k
    return np.column_stack([np.ones(len(a)), X, Hd])


def cell_metrics(cell):
    f, res = cell["f"], cell["res"]
    a_oos = cell["extra"]["anchor_bar"].astype(np.int64)
    a_cal = cell["extrac"]["anchor_bar"].astype(np.int64)
    out = {"agree": {}}
    ks = fit_k(cell)
    P = {}
    for i, h in enumerate(H):
        lab, mask = lab_mask(f, i, h)
        p = p_up(f, h)
        P[h] = p
        y = f.y[:, i]
        sig = f.sigma(h)
        mu = f.delta[h]
        crps = float(np.mean(gaussian_crps(y, mu, sig)))
        s = res["scores"]
        base = s[f"baseline/const_var/{h}/variance/crps"]
        m = {"auc": auc(lab, mask, p), "brier": brier(lab, mask, p), "bce": bce(lab, mask, p), "crps": crps,
             "crpss": 1 - crps / base, "n": len(y)}
        # rv_gauss
        base_rv = np.sqrt(trail_ms(a_oos, 60)) * math.sqrt(STEPS[h]) * f.last_close
        crps_rv = float(np.mean(gaussian_crps(y, np.zeros_like(y), np.maximum(ks[h] * base_rv, 1e-9))))
        m["crps_rvgauss"] = crps_rv
        m["crpss_vs_rvgauss"] = 1 - crps / crps_rv
        m["k_rvgauss"] = ks[h]
        # HAR
        Xc = har_design(a_cal)
        tgt = np.log(fut_rv(a_cal, STEPS[h]) + EPS)
        beta, *_ = np.linalg.lstsq(Xc, tgt, rcond=None)
        har = har_design(a_oos) @ beta
        absy = np.abs(y)
        m["sp_net_absy"] = float(stats.spearmanr(sig, absy).correlation)
        m["sp_har_absy"] = float(stats.spearmanr(har, absy).correlation)
        m["sp_net_minus_har"] = m["sp_net_absy"] - m["sp_har_absy"]
        e2 = (y - mu) ** 2
        s2 = np.maximum(sig, 1e-9) ** 2
        m["qlike"] = float(np.mean(np.log(s2) + e2 / s2))
        m["cov90"] = s.get(f"{h}/variance/coverage90")
        m["width90"] = s.get(f"{h}/variance/width90")
        m["sp_var_err2_scorer"] = s.get(f"{h}/variance/corr_var_err2_spearman")
        # agreement with result.json
        for mine, key in (("auc", f"{h}/direction/auc"), ("brier", f"{h}/direction/brier"),
                          ("crps", f"{h}/variance/crps"), ("crpss", f"{h}/variance/crpss")):
            if s.get(key) is not None:
                out["agree"][f"{h}/{mine}"] = abs(m[mine] - s[key])
        m["logreg_lags_auc"] = s.get(f"baseline/logreg_lags/{h}/direction/auc")
        out[h] = m
    # P(up) rank correlation across horizons within the fold
    out["spear_h"] = {"h0-h1": float(stats.spearmanr(P["h0"], P["h1"]).correlation),
                      "h1-h2": float(stats.spearmanr(P["h1"], P["h2"]).correlation),
                      "h0-h2": float(stats.spearmanr(P["h0"], P["h2"]).correlation)}
    out["auc_mean"] = float(np.mean([out[h]["auc"] for h in H]))
    out["lr13_auc"] = lr13_auc(cell)
    return out


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m, sd = x.mean(), x.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return {"mean": float(m), "sd": float(sd), "se": float(sd / math.sqrt(n)), "lo": float(m - half),
            "hi": float(m + half), "n": n}


def main():
    selftest = "--selftest" in sys.argv
    folds = FOLDS if not selftest else [-10]
    summary = {"folds": folds, "cells": {}, "paired": {}}
    cache = {}

    def get(scn, conf, fold):
        key = (scn, conf, fold)
        if key not in cache:
            d = find_cell(scn, conf, fold)
            cache[key] = cell_metrics(load_cell(d)) if d else None
            if d:
                summary["cells"][f"{scn}/{conf}/{fold}"] = {"dir": d.name, **cache[key]}
        return cache[key]

    ctrl = {fo: get("acc_recheck_binance", "control", fo) for fo in folds}
    mx = 0.0
    for fo, m in ctrl.items():
        if m:
            mx = max(mx, max(m["agree"].values()))
    summary["max_abs_disagreement_with_result_json_control"] = mx
    print("control cells:", sum(v is not None for v in ctrl.values()), "max |mine - result.json|", mx)
    if selftest:
        print(json.dumps(ctrl[-10], indent=1, default=float)[:3000])
        return
    for arm, (scn, conf) in ARMS.items():
        am = {fo: get(scn, conf, fo) for fo in folds}
        fl = [fo for fo in folds if am[fo] and ctrl[fo]]
        if not fl:
            continue
        mxa = max(max(am[fo]["agree"].values()) for fo in fl)
        P = {"folds": fl, "max_abs_disagreement_with_result_json": mxa}

        def diff(fn):
            return tci([fn(am[fo]) - fn(ctrl[fo]) for fo in fl])

        P["arm_minus_control"] = {}
        for h in H:
            for k in ("auc", "brier", "bce", "crpss", "crpss_vs_rvgauss", "sp_net_absy", "sp_net_minus_har", "qlike",
                      "cov90", "width90"):
                P["arm_minus_control"][f"{h}/{k}"] = diff(lambda m, h=h, k=k: m[h][k])
        P["arm_minus_control"]["auc_mean_h0h1h2"] = diff(lambda m: m["auc_mean"])
        for pair in ("h0-h1", "h1-h2", "h0-h2"):
            P["arm_minus_control"][f"spearman_pup_{pair}"] = diff(lambda m, pair=pair: m["spear_h"][pair])
            P["arm_spearman_pup_" + pair] = tci([am[fo]["spear_h"][pair] for fo in fl])
            P["control_spearman_pup_" + pair] = tci([ctrl[fo]["spear_h"][pair] for fo in fl])
        for h in H:
            P[f"arm_minus_lr13_{h}_auc"] = tci([am[fo][h]["auc"] - am[fo]["lr13_auc"][h] for fo in fl])
            P[f"control_minus_lr13_{h}_auc"] = tci([ctrl[fo][h]["auc"] - ctrl[fo]["lr13_auc"][h] for fo in fl])
            P[f"arm_minus_logreg_lags_{h}_auc"] = tci([am[fo][h]["auc"] - am[fo][h]["logreg_lags_auc"] for fo in fl])
            P[f"control_minus_logreg_lags_{h}_auc"] = tci([ctrl[fo][h]["auc"] - ctrl[fo][h]["logreg_lags_auc"] for fo in fl])
            P[f"arm_mean_{h}"] = {k: float(np.mean([am[fo][h][k] for fo in fl])) for k in
                                   ("auc", "crpss", "crpss_vs_rvgauss", "sp_net_absy", "sp_har_absy", "qlike", "cov90", "width90")}
            P[f"control_mean_{h}"] = {k: float(np.mean([ctrl[fo][h][k] for fo in fl])) for k in
                                       ("auc", "crpss", "crpss_vs_rvgauss", "sp_net_absy", "sp_har_absy", "qlike", "cov90", "width90")}
        P["lr13_auc_mean"] = {h: float(np.mean([am[fo]["lr13_auc"][h] for fo in fl])) for h in H}
        summary["paired"][arm] = P
        print(arm, "folds", fl, "max disagreement vs result.json", mxa)
    json.dump(summary, open(HERE / "summary_h.json", "w"), indent=1, default=float)
    print("wrote", HERE / "summary_h.json")


if __name__ == "__main__":
    main()
