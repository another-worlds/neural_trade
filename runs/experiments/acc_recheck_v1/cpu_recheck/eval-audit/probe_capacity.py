"""Re-score the 15 capacity_v1 cells from their stored predictions (CPU, read-only).

Per cell and horizon: AUC as the report computes it (calibrated P(up), deadband mask), raw-prob AUC,
unmasked AUC (all non-zero moves), AUC on a tradable target (entry at the next bar's open), Brier
(calibrated / constant 0.5 / cal-block prior / Platt with intercept fit on cal), temperature-fit status,
CRPS of the served Gaussian, of the raw-mean Gaussian, of the report's const_var reference and of a
trailing-realised-vol reference fit on the cal block. Block-bootstrap SE per cell; paired over folds.
"""
import json
import glob
import os
import sys

import numpy as np
import neural_trade  # noqa: F401  (before anything TF-related)
from neural_trade.evaluation.frame import PredictionFrame
from neural_trade.evaluation.report import gaussian_crps
from neural_trade.metrics.direction_labels import direction_labels_np
from neural_trade.metrics.statistics import auc_score
from neural_trade.calibration.temperature_scaling import _fit_temperature_status
from sklearn.linear_model import LogisticRegression

ROOT = "D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1"
DB = 5.0
STEPS = (10, 15, 20)
RV_WIN = 60


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def trailing_rv(close, win=RV_WIN):
    """Std of 1-bar log returns over the trailing ``win`` bars ending at each row (NaN for the first rows)."""
    r = np.diff(np.log(close), prepend=np.nan)
    out = np.full(len(close), np.nan)
    c = np.nancumsum(np.r_[0, r[1:]] ** 1)
    c2 = np.nancumsum(np.r_[0, r[1:]] ** 2)
    for i in range(win, len(close)):
        s, s2 = c[i] - c[i - win], c2[i] - c2[i - win]
        out[i] = np.sqrt(max(s2 / win - (s / win) ** 2, 0.0))
    return out


def block_boot_auc(lab, p, block=80, n_boot=200, seed=0):
    n = len(lab)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    vals = []
    for _ in range(n_boot):
        st = rng.integers(0, n - block + 1, size=nb)
        idx = (st[:, None] + np.arange(block)).reshape(-1)[:n]
        vals.append(auc_score(lab[idx], p[idx]))
    return float(np.nanstd(vals, ddof=1))


def cell(path):
    oos = PredictionFrame.load_npz(os.path.join(path, "predictions_oos.npz"))
    cal = PredictionFrame.load_npz(os.path.join(path, "predictions_cal.npz"))
    rep = json.load(open(os.path.join(path, "eval_report_dev.json"), encoding="utf-8"))
    ex, exc = oos.meta["extra"], cal.meta["extra"]
    out = {"cell": rep["meta"]["cell_key"], "fold": rep["meta"]["fold"]}
    lab_o = direction_labels_np(oos.y, oos.last_close, DB)
    lab_c = direction_labels_np(cal.y, cal.last_close, DB)
    # consecutive anchors? (next-open entry needs them)
    ab = ex["anchor_bar"]
    consec = np.r_[np.diff(ab) == 1, False]
    rv_o = trailing_rv(ex["bar_close"])
    rv_c = trailing_rv(exc["bar_close"])
    for i, h in enumerate(oos.horizons):
        r = {}
        lab, m = lab_o[h]
        pc, pr = oos.prob(h, True), oos.prob(h, False)
        r["auc_report"] = rep["model"]["horizons"][h]["direction"]["auc"]
        r["auc_cal"] = auc_score(lab[m], pc[m])
        r["auc_raw"] = auc_score(lab[m], pr[m])
        r["auc_cal_se_boot"] = block_boot_auc(lab[m], pc[m])
        nz = oos.y[:, i] != 0
        r["share_zero_move"] = float(np.mean(~nz))
        r["share_masked"] = float(np.mean(~m))
        r["auc_unmasked_nonzero"] = auc_score((oos.y[nz, i] > 0).astype(float), pr[nz])
        # tradable target: enter at the next bar's open, exit at close[t+h]
        nxt_open = np.r_[ex["bar_open"][1:], np.nan]
        ytr = (oos.last_close + oos.y[:, i]) - nxt_open
        ok = consec & np.isfinite(ytr)
        ret = ytr / oos.last_close
        mt = ok & (np.abs(ret) > DB / 1e4)
        r["auc_nextopen_target"] = auc_score((ret[mt] > DB / 1e4).astype(float), pr[mt])
        r["mean_abs_open_minus_close_bps"] = float(np.nanmean(np.abs(nxt_open - oos.last_close)[ok] / oos.last_close[ok]) * 1e4)
        # logreg baseline from the report
        r["auc_logreg_report"] = rep["baselines"]["logreg_lags"]["horizons"][h]["direction"]["auc"]
        # Brier
        labc, mc = lab_c[h]
        y_t = lab[m]
        r["brier_cal"] = float(np.mean((pc[m] - y_t) ** 2))
        r["brier_raw"] = float(np.mean((pr[m] - y_t) ** 2))
        r["brier_half"] = float(np.mean((0.5 - y_t) ** 2))
        prior = float(labc[mc].mean())
        r["brier_calprior"] = float(np.mean((prior - y_t) ** 2))
        T, st = _fit_temperature_status(cal.prob(h, False)[mc], labc[mc])
        r["T_refit"], r["T_status"] = T, st
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(cal.prob(h, False)[mc])[:, None], labc[mc])
        pp = lr.predict_proba(logit(pr[m])[:, None])[:, 1]
        r["brier_platt"] = float(np.mean((pp - y_t) ** 2))
        r["platt_a"], r["platt_b"] = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        r["true_up_oos"], r["true_up_cal"] = float(y_t.mean()), prior
        r["mean_pcal_oos"] = float(pc[m].mean())
        # CRPS
        yv = oos.y[:, i]
        sig = oos.sigma(h)
        raw = oos.meta.get("delta_raw", {}).get(h)
        r["crps_served"] = float(np.mean(gaussian_crps(yv, oos.delta[h], sig)))
        r["crps_report"] = rep["model"]["horizons"][h]["variance"]["crps"]
        r["crps_rawmu"] = float(np.mean(gaussian_crps(yv, raw, sig))) if raw is not None else np.nan
        r["crps_constvar_report"] = rep["baselines"]["const_var"]["horizons"][h]["variance"]["crps"]
        r["crpss_report"] = rep["model"]["horizons"][h]["variance"].get("crpss")
        # realised-vol reference: sigma = k * rv * sqrt(steps) * close, k fit on the CAL block (min CRPS grid)
        s = STEPS[i]
        okc = np.isfinite(rv_c)
        base_c = rv_c[okc] * np.sqrt(s) * cal.last_close[okc]
        grid = np.linspace(0.5, 2.0, 61)
        crps_k = [np.mean(gaussian_crps(cal.y[okc, i], 0.0, k * base_c + 1e-9)) for k in grid]
        k = grid[int(np.argmin(crps_k))]
        oko = np.isfinite(rv_o)
        base_o = rv_o[oko] * np.sqrt(s) * oos.last_close[oko] * k
        r["rv_k"] = float(k)
        c_rv = float(np.mean(gaussian_crps(yv[oko], 0.0, base_o + 1e-9)))
        c_mod = float(np.mean(gaussian_crps(yv[oko], oos.delta[h][oko], sig[oko])))
        c_cv = r["crps_constvar_report"]
        r["crps_rvref"] = c_rv
        r["crpss_vs_rvref"] = 1 - c_mod / c_rv
        r["crpss_rvref_vs_constvar"] = 1 - c_rv / c_cv
        r["n"], r["n_scored"], r["n_eff_scored"] = len(oos), int(m.sum()), int(m.sum()) // s
        out[h] = r
    return out


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "*__f-*__s0"))):
        if not os.path.exists(os.path.join(p, "predictions_oos.npz")): continue
        rows.append(cell(p))
        print("done", rows[-1]["cell"], file=sys.stderr)
    json.dump(rows, open("capacity_rescore.json", "w"), indent=1, default=float)
    arms = sorted({r["cell"].split("__")[0] for r in rows})
    keys = ["auc_report", "auc_cal", "auc_raw", "auc_cal_se_boot", "auc_unmasked_nonzero", "auc_nextopen_target",
            "auc_logreg_report", "share_masked", "share_zero_move", "mean_abs_open_minus_close_bps",
            "brier_cal", "brier_raw", "brier_half", "brier_calprior", "brier_platt", "T_refit",
            "true_up_oos", "true_up_cal", "mean_pcal_oos", "platt_b",
            "crps_served", "crps_report", "crps_rawmu", "crps_constvar_report", "crpss_report", "crps_rvref",
            "crpss_vs_rvref", "crpss_rvref_vs_constvar", "rv_k", "n_eff_scored"]
    lines = []
    for arm in arms:
        rs = sorted([r for r in rows if r["cell"].startswith(arm + "__")], key=lambda r: r["fold"])
        lines.append(f"## {arm} folds {[r['fold'] for r in rs]}")
        for h in ("h0", "h1", "h2"):
            lines.append(f"### {h}")
            for k in keys:
                v = np.array([r[h][k] for r in rs], float)
                se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
                lines.append(f"{k:32s} mean {v.mean():+.5f} se_folds {se:.5f}  per fold " + " ".join(f"{x:+.4f}" for x in v))
            st = [r[h]["T_status"] for r in rs]
            lines.append(f"T_status {st}")
    open("capacity_rescore.txt", "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
