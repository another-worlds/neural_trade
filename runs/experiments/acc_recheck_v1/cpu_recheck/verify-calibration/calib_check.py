"""Independent re-check of the direction-calibration claim on capacity_v1 (read-only on the run store).

For every done capacity_v1 cell (3 arms x 5 folds x 3 horizons):
  - labels / mask with the run's own rule (|ret| > DIR_DEADBAND_BPS, up when ret > deadband)
  - OOS Brier of: stored calibrated P, raw P, constant 0.5, constant = cal up-rate,
    temperature-only refit by the CURRENT bounded search (T in [1e-2, 1e3]),
    temperature-only by the OLD gradient-descent fit (commit 61014d0: 500 steps, lr 0.05, from T=1),
    Platt a*z+b fitted on cal (unregularised logistic on logit(raw p)), intercept-only shift z+b.
  - implied stored T (logit(cal)/logit(raw)), cal-block mean raw P and up-rate.
Writes results.json next to this script.
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar

ROOT = "D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
EPS = 1e-7


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def nll_z(z, y):
    p = np.clip(sig(z), EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_T_bounded(z, y):
    lo, hi = np.log(1e-2), np.log(1e3)
    r = minimize_scalar(lambda lt: nll_z(z / np.exp(lt), y), bounds=(lo, hi), method="bounded",
                        options={"xatol": 1e-10, "maxiter": 500})
    lt = float(r.x)
    for c in (lo, hi):
        if nll_z(z / np.exp(c), y) < nll_z(z / np.exp(lt), y):
            lt = c
    return float(np.exp(lt))


def fit_T_gd(z, y, n_steps=500, lr=0.05):
    """Copy of the fit at commit 61014d0 (the code that calibrated capacity_v1)."""
    T = 1.0
    best_T, best = T, float("inf")
    for _ in range(n_steps):
        sz = z / T
        p = np.clip(sig(sz), EPS, 1 - EPS)
        g = np.mean((p - y) * (-z / T ** 2))
        T = max(T - lr * g, 1e-3)
        v = nll_z(sz, y)
        if v < best:
            best, best_T = v, T
    return float(best_T)


def fit_platt(z, y):
    def f(w):
        s = w[0] * z + w[1]
        p = np.clip(sig(s), EPS, 1 - EPS)
        v = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        g = p - y
        return v, np.array([np.mean(g * z), np.mean(g)])
    r = minimize(f, x0=np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
    return float(r.x[0]), float(r.x[1])


def fit_shift(z, y):
    def f(w):
        p = np.clip(sig(z + w[0]), EPS, 1 - EPS)
        v = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return v, np.array([np.mean(p - y)])
    r = minimize(f, x0=np.array([0.0]), jac=True, method="L-BFGS-B")
    return float(r.x[0])


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def labels(yd, lc, db_bps):
    ret = yd / (lc + 1e-12)
    db = db_bps / 1e4
    return (ret > db).astype(float), np.abs(ret) > db


def deadband(cell):
    for line in open(os.path.join(cell, "config.yaml"), encoding="utf-8"):
        if line.startswith("DIR_DEADBAND_BPS:"):
            return float(line.split(":")[1].split("#")[0])
    raise KeyError("DIR_DEADBAND_BPS")


def main():
    cells = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "*__s0"))):
        res = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
        if res.get("status") != "done":
            continue
        cells[res["cell_key"]] = d  # sorted by stamp: a later done cell replaces an earlier one
    rows = []
    for key, d in sorted(cells.items()):
        arm, fold = key.split("__")[0], int(key.split("__")[1][2:])
        res = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))["scores"]
        db = deadband(d)
        oos = np.load(os.path.join(d, "predictions_oos.npz"))
        cal = np.load(os.path.join(d, "predictions_cal.npz"))
        for i, h in enumerate(["h0", "h1", "h2"]):
            yc, mc = labels(cal["y"][:, i], cal["last_close"], db)
            yo, mo = labels(oos["y"][:, i], oos["last_close"], db)
            pc_raw = cal[f"direction_prob__{h}"]
            pc_cal = cal[f"direction_prob_calibrated__{h}"]
            po_raw = oos[f"direction_prob__{h}"]
            po_cal = oos[f"direction_prob_calibrated__{h}"]
            zc, yc_m = logit(pc_raw[mc]), yc[mc]
            zo, yo_m = logit(po_raw[mo]), yo[mo]
            # implied stored T (robust median over |z|>0.05)
            zr, zk = logit(po_raw), logit(po_cal)
            sel = np.abs(zr) > 0.05
            T_impl = float(np.median(zr[sel] / zk[sel]))
            T_b = fit_T_bounded(zc, yc_m)
            T_g = fit_T_gd(zc, yc_m)
            a, b = fit_platt(zc, yc_m)
            s = fit_shift(zc, yc_m)
            up_cal = float(yc_m.mean())
            row = dict(
                arm=arm, fold=fold, h=h, n_oos=int(mo.sum()), n_cal=int(mc.sum()),
                cal_mean_raw_p_masked=float(pc_raw[mc].mean()), cal_mean_raw_p_all=float(pc_raw.mean()),
                cal_up_rate_masked=up_cal, cal_mean_cal_p_masked=float(pc_cal[mc].mean()),
                oos_mean_raw_p=float(po_raw[mo].mean()), oos_up_rate=float(yo_m.mean()),
                oos_mean_cal_p=float(po_cal[mo].mean()),
                T_implied=T_impl, T_gd_refit=T_g, T_bounded=T_b, platt_a=a, platt_b=b, shift_b=s,
                brier_stored_cal=brier(po_cal[mo], yo_m),
                brier_result_json=float(res[f"{h}/direction/brier"]),
                brier_raw=brier(po_raw[mo], yo_m),
                brier_half=brier(np.full(mo.sum(), 0.5), yo_m),
                brier_const_calrate=brier(np.full(mo.sum(), up_cal), yo_m),
                brier_class_prior_json=float(res[f"baseline/class_prior/{h}/direction/brier"]),
                brier_T_bounded=brier(sig(zo / T_b), yo_m),
                brier_T_gd=brier(sig(zo / T_g), yo_m),
                brier_platt=brier(sig(a * zo + b), yo_m),
                brier_shift=brier(sig(zo + s), yo_m),
            )
            # per-sample losses for a block bootstrap of (platt - stored_cal) and (platt - calrate) within the fold
            rows.append(row)
            np.savez_compressed(
                os.path.join(os.path.dirname(OUT), f"loss_{arm}_{fold}_{h}.npz"),
                stored=(po_cal[mo] - yo_m) ** 2, platt=(sig(a * zo + b) - yo_m) ** 2,
                calrate=(up_cal - yo_m) ** 2, half=(0.5 - yo_m) ** 2, tb=(sig(zo / T_b) - yo_m) ** 2)
        print(key, "done", file=sys.stderr)
    json.dump(rows, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
