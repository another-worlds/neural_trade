"""acc_recheck_v1 part B analysis (CPU only). Usage:
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=D:/Разобрать/nt/nt_exp_acc_binance/src python analyze_binance.py
Writes summary_binance.json and REPORT_binance_tables.txt next to this file."""
import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import neural_trade  # noqa: F401
from neural_trade.experiments.scorer import load_block
from neural_trade.evaluation.report import gaussian_crps
from neural_trade.metrics.direction_labels import direction_labels_np

HERE = Path(__file__).resolve().parent
MAIN = Path("D:/Разобрать/nt/neural_trade")
CSV = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
FOLDS = [-10, -9, -8, -7, -6, -5, -4, -3, -2, -1]
DEV = FOLDS[:-1]
H = ["h0", "h1", "h2"]
DB = 5.0
W = 59  # anchor = window start + 59

df = pd.read_csv(CSV)
C = df["close"].to_numpy(float)
Hh, Ll, V, O = (df[k].to_numpy(float) for k in ("high", "low", "volume", "open"))
TS = pd.to_datetime(df["timestamp"])
lc_ = np.log(C)
r1 = np.concatenate([[0.0], np.diff(lc_)])


def roll_mean(x, k):
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[k - 1:] = (cs[k:] - cs[:-k]) / k
    return out


def roll_std(x, k):
    m = roll_mean(x, k)
    m2 = roll_mean(x * x, k)
    return np.sqrt(np.maximum(m2 - m * m, 0) * k / (k - 1))


def roll_max(x, k):
    return pd.Series(x).rolling(k).max().to_numpy()


def roll_min(x, k):
    return pd.Series(x).rolling(k).min().to_numpy()


r2 = r1 ** 2
RV = {k: roll_mean(r2, k) for k in (15, 60, 240, 1440)}  # mean squared 1-min log return
rv60 = np.sqrt(RV[60])
ret = {k: lc_ - np.concatenate([np.full(k, np.nan), lc_[:-k]]) for k in (1, 5, 15, 60)}
g = np.clip(r1, 0, None)
l_ = np.clip(-r1, 0, None)
ag, al = roll_mean(g, 14), roll_mean(l_, 14)
rsi = ag / (ag + al + 1e-12)
ma20, sd20 = roll_mean(C, 20), roll_std(C, 20)
ma60, sd60 = roll_mean(C, 60), roll_std(C, 60)
lv = np.log1p(V)
volz = (lv - roll_mean(lv, 60)) / (roll_std(lv, 60) + 1e-9)
pos60 = (C - roll_min(Ll, 60)) / (roll_max(Hh, 60) - roll_min(Ll, 60) + 1e-9)
F13 = np.stack([ret[1], ret[5], ret[15], ret[60], rsi, (C - (ma20 - 2 * sd20)) / (4 * sd20 + 1e-9),
                (C - ma20) / (sd20 + 1e-9), (C - ma60) / (sd60 + 1e-9), np.sqrt(RV[15]), rv60,
                np.log(Hh / Ll), volz, pos60], 1)
HOUR = TS.dt.hour.to_numpy()
HARF = np.stack([np.log(RV[k] + 1e-12) for k in (15, 60, 240, 1440)], 1)


def har_design(a):
    hd = np.zeros((len(a), 24))
    hd[np.arange(len(a)), HOUR[a]] = 1.0
    return np.concatenate([HARF[a], hd], 1)


def tci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return {"mean": float(x.mean()) if n else None, "n": n}
    m, sd = x.mean(), x.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return {"mean": float(m), "sd": float(sd), "lo": float(m - half), "hi": float(m + half), "n": n}


def auc(t, p):
    t = np.asarray(t) > 0.5
    return float(roc_auc_score(t, p)) if 0 < t.sum() < len(t) else float("nan")


def bce(t, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))


def sp(a, b):
    return float(stats.spearmanr(a, b).correlation)


def cell_dir(fold):
    d = glob.glob(str(MAIN / "runs/scenarios/acc_recheck_binance" / f"*control__f{fold}__s0*"))
    d = [x for x in d if (Path(x) / "result.json").exists()]
    return Path(d[0]) if d else None


def anchors(meta_block):
    return meta_block["start"] + W + np.arange(meta_block["n"])


def analyse(fold):
    d = cell_dir(fold)
    if d is None:
        return None
    meta = json.load(open(d / "meta.json"))
    res = json.load(open(d / "result.json"))
    S = res["scores"]
    b = meta["blocks"]
    f, _, xo = load_block(d / "predictions_oos.npz")
    fc, _, xc = load_block(d / "predictions_cal.npz")
    a_o = np.asarray(xo["anchor_bar"], int)
    a_c = np.asarray(xc["anchor_bar"], int)
    a_t = anchors(b["train"])
    chk = {"oos_anchor_match": bool(a_o[0] == b["test"]["start"] + W and len(a_o) == b["test"]["n"]),
           "train_ts_first": str(TS[a_t[0]]), "train_ts_last": str(TS[a_t[-1]]),
           "meta_train": [b["train"]["first_timestamp"], b["train"]["last_timestamp"]],
           "oos_ts": [str(TS[a_o[0]]), str(TS[a_o[-1]])], "meta_test": [b["test"]["first_timestamp"], b["test"]["last_timestamp"]]}
    out = {"run_id": res["run_id"], "fold": fold, "check": chk, "h": {}, "test_span": chk["meta_test"],
           "train_s": res["train_s"], "wall_s": res["wall_s"], "weights_epoch": S.get("train/weights_epoch"),
           "epochs_run": S.get("train/epochs_run"), "n_oos": len(f)}
    steps = [int(x) for x in f.horizon_steps]
    lab_o = direction_labels_np(f.y, f.last_close, DB)
    lab_c = direction_labels_np(fc.y, fc.last_close, DB)
    # training targets
    close_tr = C[a_t]
    y_tr = np.stack([C[a_t + s] - close_tr for s in steps], 1)
    lab_t = direction_labels_np(y_tr, close_tr, DB)
    # features
    F_o, F_t = F13[a_o], F13[a_t]
    Hd_o, Hd_t = har_design(a_o), har_design(a_t)
    # lags baseline stored
    for i, h in enumerate(H):
        s = steps[i]
        y = f.y[:, i]
        lab, m = lab_o[h]
        labc, mc = lab_c[h]
        labt, mt = lab_t[h]
        p_cal = np.asarray(f.prob(h), float)
        p_raw = np.asarray(f.direction_prob[h], float)
        t = lab[m]
        base_cal = float(labc[mc].mean())
        r = {"n_masked": int(m.sum()), "n_eff": len(y) // s, "true_up_rate": float(t.mean()), "base_cal": base_cal}
        r["auc_masked"] = auc(t, p_cal[m])
        r["auc_masked_raw"] = auc(t, p_raw[m])
        r["auc_stored"] = S[f"{h}/direction/auc"]
        nz = y != 0
        r["auc_unmasked"] = auc((y[nz] > 0).astype(float), p_cal[nz])
        r["n_nonzero"] = int(nz.sum())
        r["brier"] = float(np.mean((t - p_cal[m]) ** 2))
        r["brier_stored"] = S[f"{h}/direction/brier"]
        r["brier_prior"] = float(np.mean((t - base_cal) ** 2))
        r["brier_minus_prior"] = r["brier"] - r["brier_prior"]
        r["bce"] = bce(t, p_cal[m])
        r["bce_prior"] = bce(t, np.full(t.shape, base_cal))
        # baselines (train block only)
        mtr = mt
        sc = StandardScaler().fit(F_t[np.all(np.isfinite(F_t), 1)])
        ok = np.all(np.isfinite(F_t), 1) & mtr
        lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(F_t[ok]), labt[ok])
        F_o_ok = np.nan_to_num(sc.transform(np.nan_to_num(F_o)))
        p13 = lr.predict_proba(F_o_ok)[:, 1]
        r["auc_lr13"] = auc(t, p13[m])
        r["auc_lr13_unmasked"] = auc((y[nz] > 0).astype(float), p13[nz])
        r["brier_lr13"] = float(np.mean((t - p13[m]) ** 2))
        r["bce_lr13"] = bce(t, p13[m])
        r["auc_logreg_lags"] = S[f"baseline/logreg_lags/{h}/direction/auc"]
        r["brier_logreg_lags"] = S[f"baseline/logreg_lags/{h}/direction/brier"]
        sc15_tr = -ret[15][a_t]
        a_tr_auc = auc(labt[mtr], sc15_tr[mtr])
        sign = 1.0 if a_tr_auc >= 0.5 else -1.0
        r["contrarian_sign"] = sign
        r["contrarian_train_auc"] = a_tr_auc
        r["auc_contrarian"] = auc(t, sign * (-ret[15][a_o])[m])
        r["auc_contrarian_unmasked"] = auc((y[nz] > 0).astype(float), sign * (-ret[15][a_o])[nz])
        # variance
        sig = np.asarray(f.sigma(h), float)
        var = sig ** 2
        dl = np.asarray(f.delta[h], float)
        crps_n = gaussian_crps(y, dl, sig)
        r["crps"] = float(crps_n.mean())
        r["crps_stored"] = S[f"{h}/variance/crps"]
        base_crps = S[f"baseline/const_var/{h}/variance/crps"]
        r["crpss_const_var"] = 1 - r["crps"] / base_crps
        r["crpss_stored"] = S[f"{h}/variance/crpss"]
        r["sp_absmove"] = sp(sig, np.abs(y))
        r["sp_sqmove"] = sp(var, y ** 2)
        r["sp_err2"] = sp(var, (y - dl) ** 2)
        r["sp_err2_stored"] = S[f"{h}/variance/corr_var_err2_spearman"]
        r["qlike"] = float(np.mean(np.log(var) + y ** 2 / var))
        r["coverage90"] = S[f"{h}/variance/coverage90"]
        r["width90"] = S[f"{h}/variance/width90"]
        # rv_gauss: k from cal block only
        scale_c = rv60[a_c] * math.sqrt(s) * fc.last_close
        r["rv_k_mle"] = math.sqrt(np.mean(fc.y[:, i] ** 2 / scale_c ** 2))  # blew up in fold -2 (near-zero rv60 bars in cal)
        grid = np.exp(np.linspace(math.log(0.3), math.log(5.0), 300))
        k = float(grid[int(np.argmin([gaussian_crps(fc.y[:, i], 0.0, kk * scale_c).mean() for kk in grid]))])  # CRPS-optimal k on cal
        sg_rv = k * rv60[a_o] * math.sqrt(s) * f.last_close
        r["rv_k"] = k
        crps_rv = gaussian_crps(y, 0.0, sg_rv)
        r["crps_rv_gauss"] = float(crps_rv.mean())
        r["crpss_rv_gauss_vs_const"] = 1 - r["crps_rv_gauss"] / base_crps
        r["crpss_vs_rv_gauss"] = 1 - r["crps"] / r["crps_rv_gauss"]
        r["sp_rv_absmove"] = sp(sg_rv, np.abs(y))
        r["qlike_rv_gauss"] = float(np.mean(np.log(sg_rv ** 2) + y ** 2 / sg_rv ** 2))
        r["coverage90_rv_gauss"] = float(np.mean(np.abs(y) <= 1.6449 * sg_rv))
        r["width90_rv_gauss"] = float(np.mean(2 * 1.6449 * sg_rv))
        # HAR: least squares in logs on the training block, smearing correction
        okh = np.all(np.isfinite(Hd_t), 1)
        ly = np.log(y_tr[:, i] ** 2 + 1.0)
        coef, *_ = np.linalg.lstsq(Hd_t[okh], ly[okh], rcond=None)
        resid = ly[okh] - Hd_t[okh] @ coef
        smear = float(np.mean(np.exp(resid)))
        var_har = np.exp(Hd_o @ coef) * smear
        sg_har = np.sqrt(var_har)
        crps_har = gaussian_crps(y, 0.0, sg_har)
        r["crps_har"] = float(crps_har.mean())
        r["crpss_har_vs_const"] = 1 - r["crps_har"] / base_crps
        r["crpss_vs_har"] = 1 - r["crps"] / r["crps_har"]
        r["sp_har_absmove"] = sp(sg_har, np.abs(y))
        r["sp_har_err2"] = sp(var_har, y ** 2)
        r["qlike_har"] = float(np.mean(np.log(var_har) + y ** 2 / var_har))
        r["coverage90_har"] = float(np.mean(np.abs(y) <= 1.6449 * sg_har))
        r["width90_har"] = float(np.mean(2 * 1.6449 * sg_har))
        out["h"][h] = r
    bt = {k: S.get(k) for k in ("backtest/sharpe_net", "backtest/n_trades", "backtest/total_return",
                                 "backtest/max_drawdown", "backtest/hit_rate",
                                 "backtest/buy_and_hold/sharpe_net", "backtest/buy_and_hold/total_return",
                                 "backtest/random_same_freq/random_mean_sharpe_net",
                                 "backtest/random_same_freq/percentile_sharpe_net")}
    out["backtest"] = bt
    return out


METRICS = ["auc_masked", "auc_unmasked", "brier_minus_prior", "bce", "sp_absmove", "sp_sqmove", "sp_err2", "qlike",
           "crps", "crpss_const_var", "crpss_vs_rv_gauss", "coverage90", "width90"]
PAIRS = [("auc_masked", "auc_logreg_lags"), ("auc_masked", "auc_lr13"), ("auc_masked", "auc_contrarian"),
         ("auc_unmasked", "auc_lr13_unmasked"), ("auc_unmasked", "auc_contrarian_unmasked"),
         ("brier", "brier_lr13"), ("brier", "brier_logreg_lags"), ("bce", "bce_lr13"),
         ("sp_absmove", "sp_har_absmove"), ("sp_absmove", "sp_rv_absmove"),
         ("crps", "crps_har"), ("crps", "crps_rv_gauss"), ("qlike", "qlike_har"), ("qlike", "qlike_rv_gauss"),
         ("crpss_const_var", "crpss_har_vs_const"), ("crpss_const_var", "crpss_rv_gauss_vs_const")]


def main():
    cells = {fo: analyse(fo) for fo in FOLDS}
    cells = {k: v for k, v in cells.items() if v}
    summ = {"cells": cells, "folds_present": sorted(cells)}
    dev = [fo for fo in DEV if fo in cells]
    agg, paired = {}, {}
    for h in H:
        for mt in METRICS + ["auc_lr13", "auc_logreg_lags", "auc_contrarian", "crps_har", "crps_rv_gauss",
                             "sp_har_absmove", "sp_rv_absmove", "qlike_har", "qlike_rv_gauss", "crpss_har_vs_const",
                             "crpss_rv_gauss_vs_const", "brier", "brier_prior", "brier_lr13", "brier_logreg_lags",
                             "auc_lr13_unmasked", "auc_contrarian_unmasked", "bce_lr13", "bce_prior"]:
            agg[f"{h}/{mt}"] = tci([cells[fo]["h"][h][mt] for fo in dev])
        for a, bname in PAIRS:
            paired[f"{h}/{a} minus {bname}"] = tci([cells[fo]["h"][h][a] - cells[fo]["h"][h][bname] for fo in dev])
    bt = {}
    for k in ("backtest/sharpe_net", "backtest/buy_and_hold/sharpe_net",
              "backtest/random_same_freq/random_mean_sharpe_net", "backtest/total_return", "backtest/n_trades"):
        bt[k] = tci([cells[fo]["backtest"][k] for fo in dev])
    summ["mean_dev"], summ["paired_dev"], summ["backtest_dev"] = agg, paired, bt
    # agreement with result.json
    mx = {}
    for key, st in (("auc_masked", "auc_stored"), ("brier", "brier_stored"), ("crps", "crps_stored"),
                    ("crpss_const_var", "crpss_stored"), ("sp_err2", "sp_err2_stored")):
        mx[key] = float(max(abs(c["h"][h][key] - c["h"][h][st]) for c in cells.values() for h in H))
    summ["max_abs_diff_vs_result_json"] = mx
    json.dump(summ, open(HERE / "summary_binance.json", "w"), indent=1, default=str)
    # text tables
    L = []
    L.append("Per-cell (fold: h0/h1/h2)  auc_masked | auc_unmasked | brier-prior | sp_absmove | crpss_const | crpss_vs_rv")
    for fo, c in sorted(cells.items()):
        row = []
        for mt in ("auc_masked", "auc_unmasked", "brier_minus_prior", "sp_absmove", "crpss_const_var", "crpss_vs_rv_gauss"):
            row.append(mt + "=" + "/".join(f"{c['h'][h][mt]:+.4f}" for h in H))
        L.append(f"fold {fo:>3} {c['run_id']}: " + " ".join(row))
    L.append("")
    L.append(f"Mean over folds {dev[0]}..{dev[-1]} (n={len(dev)}, t interval 8 df): mean [lo, hi]")
    for k, v in agg.items():
        if "lo" in v:
            L.append(f"  {k:40s} {v['mean']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}]  sd {v['sd']:.5f}")
    L.append("")
    L.append("Paired network minus baseline over dev folds")
    for k, v in paired.items():
        if "lo" in v:
            L.append(f"  {k:48s} {v['mean']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}]")
    L.append("")
    L.append("Backtest (zero cost) over dev folds")
    for k, v in bt.items():
        if "lo" in v:
            L.append(f"  {k:50s} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]")
    L.append("max abs diff recomputed vs result.json: " + json.dumps(mx))
    (HERE / "REPORT_binance_tables.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
