"""acc_recheck_v1 CPU re-check, label "stacking": does the default network carry information beyond simple
baselines on the part B Binance BTC/USDT cells (folds -10..-2 dev, -1 test shown separately)?

Direction: per fold and horizon, logistic regressions fitted on the CAL block (labels and 5 bps mask from
neural_trade.metrics.direction_labels.direction_labels_np, the scorer's rule), scored on the OOS block:
  lr13 alone | lr13 + network raw logit | lr13 + deep logit | lr13 + skip logit + deep logit
  (deep = raw logit minus the DIRECTION_SKIP logit rebuilt from the close window and weights.h5),
plus a sensitivity: lr13 fitted on the TRAIN block, then a 2-input stack [lr13_train logit, net logit] on cal.
Partial correlation of the network logit with the label given the 13 features (OOS, OLS residuals) and given the
cal-fitted lr13 score.
Variance: per fold and horizon, on cal: log((y/lc)^2 + q) on HAR (4 log RV + 24 hour dummies) [+ network log
variance in return units]; OLS + smearing (Spearman with |move|) and a QLIKE-fitted version (QLIKE); CRPS of the
cal-fitted blend sigma^2 = a v_net + b v_HAR (a, b >= 0, CRPS on cal, mean 0) against b-only (scaled HAR) and
a-only (scaled net).
Usage: CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=D:/Разобрать/nt/neural_trade/src python -B stack_binance.py
"""
import glob
import json
import math
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import neural_trade  # noqa: F401
from neural_trade.evaluation.report import gaussian_crps
from neural_trade.experiments.scorer import load_block
from neural_trade.metrics.direction_labels import direction_labels_np

OUT = Path(__file__).resolve().parent
MAIN = Path("D:/Разобрать/nt/neural_trade")
CSV = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
FOLDS = [-10, -9, -8, -7, -6, -5, -4, -3, -2, -1]
DEV = FOLDS[:-1]
H = ["h0", "h1", "h2"]
DB = 5.0
W = 59
Q_RET = 1e-8  # (1 bp)^2 added inside the log of the squared return (zero moves exist)

df = pd.read_csv(CSV)
C = df["close"].to_numpy(float)
Hh, Ll, V = (df[k].to_numpy(float) for k in ("high", "low", "volume"))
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


# --- the lr13 features and HAR features exactly as part B's analyze_binance.py builds them
r2 = r1 ** 2
RV = {k: roll_mean(r2, k) for k in (15, 60, 240, 1440)}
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
pos60 = (C - pd.Series(Ll).rolling(60).min().to_numpy()) / (
    pd.Series(Hh).rolling(60).max().to_numpy() - pd.Series(Ll).rolling(60).min().to_numpy() + 1e-9)
F13 = np.stack([ret[1], ret[5], ret[15], ret[60], rsi, (C - (ma20 - 2 * sd20)) / (4 * sd20 + 1e-9),
                (C - ma20) / (sd20 + 1e-9), (C - ma60) / (sd60 + 1e-9), np.sqrt(RV[15]), rv60,
                np.log(Hh / Ll), volz, pos60], 1)
HOUR = TS.dt.hour.to_numpy()
HARF = np.stack([np.log(RV[k] + 1e-12) for k in (15, 60, 240, 1440)], 1)
SKIP_LAGS = (1, 5, 10, 15, 20, 30)


def har_design(a):
    hd = np.zeros((len(a), 24))
    hd[np.arange(len(a)), HOUR[a]] = 1.0
    return np.concatenate([HARF[a], hd], 1)


def skip_feats(a, lc, scale):
    Wn = (C[a[:, None] + np.arange(-59, 1)] - lc[:, None]) / scale
    Wn = Wn.astype(np.float32).astype(float)
    last = Wn[:, -1:]
    cols = [last - Wn[:, -1 - k:-k] for k in SKIP_LAGS] + [last - Wn[:, :1]]
    vol = np.std(Wn[:, 1:] - Wn[:, :-1], axis=1, ddof=0, keepdims=True)
    return np.concatenate(cols + [np.log(vol + 1e-6)], axis=1)


def skip_kernels(d):
    k = {}
    with h5py.File(d / "weights.h5", "r") as hf:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and "_skip" in name and "kernel" in name:
                k.setdefault(name.split("/")[-2], []).append(np.array(obj).reshape(-1))
        hf.visititems(visit)
    out = {}
    for name, arrs in k.items():
        assert all(np.array_equal(arrs[0], x) for x in arrs), name
        out[name] = arrs[0]
    return out


def tci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    m, sd = x.mean(), x.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    p = 2 * stats.t.sf(abs(m) / (sd / math.sqrt(n)), n - 1) if sd > 0 else float("nan")
    return {"mean": float(m), "lo": float(m - half), "hi": float(m + half), "sd": float(sd), "n": n,
            "p": float(p), "n_pos": int((x > 0).sum())}


def auc(t, s):
    return float(roc_auc_score(t, s))


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_lr(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X), y)
    return lambda Z: m.decision_function(sc.transform(Z))


def block_boot_se(lab, sa, sb, blk=1440, B=200, seed=0):
    """Circular block bootstrap (day blocks, in the masked-sample order) of AUC(sa) - AUC(sb)."""
    rng = np.random.default_rng(seed)
    n = len(lab)
    nb = int(np.ceil(n / blk))
    out = []
    for _ in range(B):
        idx = ((rng.integers(0, n, nb)[:, None] + np.arange(blk)[None, :]).ravel() % n)[:n]
        lb = lab[idx]
        if lb.min() == lb.max():
            continue
        out.append(roc_auc_score(lb, sa[idx]) - roc_auc_score(lb, sb[idx]))
    return float(np.std(out))


def partial_corr(t, x, Z):
    """corr of residuals of t and x after OLS on Z (with intercept)."""
    Zs = np.column_stack([np.ones(len(Z)), StandardScaler().fit_transform(Z)])
    rt = t - Zs @ np.linalg.lstsq(Zs, t, rcond=None)[0]
    rx = x - Zs @ np.linalg.lstsq(Zs, x, rcond=None)[0]
    return float(np.corrcoef(rt, rx)[0, 1])


def qlike(r2v, v):
    return float(np.mean(np.log(v) + r2v / v))


def fit_qlike(X, r2v):
    """log v = [1, X_std] b minimizing QLIKE (convex); returns predictor of v."""
    sc = StandardScaler().fit(X)
    Z = np.column_stack([np.ones(len(X)), sc.transform(X)])
    b0 = np.zeros(Z.shape[1])
    b0[0] = math.log(np.mean(r2v))

    def f(b):
        e = Z @ b
        w = r2v * np.exp(-e)
        return float(np.mean(e + w)), Z.T @ (1 - w) / len(e)

    res = minimize(f, b0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    b = res.x
    return lambda Xn: np.exp(np.column_stack([np.ones(len(Xn)), sc.transform(Xn)]) @ b)


def fit_ols_log(X, tlog):
    sc = StandardScaler().fit(X)
    m = LinearRegression().fit(sc.transform(X), tlog)
    smear = float(np.mean(np.exp(tlog - m.predict(sc.transform(X)))))
    return lambda Xn: np.exp(m.predict(sc.transform(Xn))) * smear


def fit_blend(y, v1, v2, which):
    """a, b >= 0 minimizing mean Gaussian CRPS(y; 0, sqrt(a v1 + b v2)) on the fitting block.
    which: 'ab' both, 'a' v1 only, 'b' v2 only. Optimised in log space (a, b > 0), plus a corner check."""
    my2 = float(np.mean(np.asarray(y) ** 2))
    s1, s2 = np.mean(v1) / my2, np.mean(v2) / my2  # u = v rescaled to the mean squared move: a, b ~ 1
    u1, u2 = v1 / s1, v2 / s2

    def crps(a, b):
        return float(gaussian_crps(y, 0.0, np.sqrt(np.maximum(a * u1 + b * u2, 1e-30))).mean())

    best = None
    if which == "a":
        grid = [(math.exp(t), 0.0) for t in np.linspace(-3, 3, 121)]
    elif which == "b":
        grid = [(0.0, math.exp(t)) for t in np.linspace(-3, 3, 121)]
    else:
        grid = [(math.exp(t1), math.exp(t2)) for t1 in np.linspace(-4, 2, 25) for t2 in np.linspace(-4, 2, 25)]
        grid += [(math.exp(t), 0.0) for t in np.linspace(-3, 3, 61)] + [(0.0, math.exp(t)) for t in np.linspace(-3, 3, 61)]
    for a, b in grid:
        c = crps(a, b)
        if best is None or c < best[0]:
            best = (c, a, b)
    # local refine in log space on the free coordinates
    c0, a0, b0 = best
    free = [i for i, v in enumerate((a0, b0)) if v > 0]
    x0 = np.log([max(a0, 1e-12), max(b0, 1e-12)])[free]

    def obj(x):
        ab = [a0, b0]
        for j, i in enumerate(free):
            ab[i] = math.exp(x[j])
        return crps(*ab)

    res = minimize(obj, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 400})
    ab = [a0, b0]
    for j, i in enumerate(free):
        ab[i] = math.exp(res.x[j])
    if res.fun > c0:
        ab = [a0, b0]
    a, b = ab
    # a, b in the original units
    return a / s1, b / s2, (a * u1 + b * u2)


def cell_dir(fold):
    d = [x for x in glob.glob(str(MAIN / "runs/scenarios/acc_recheck_binance" / f"*control__f{fold}__s0*"))
         if (Path(x) / "result.json").exists()]
    return Path(d[0])


def analyse(fold):
    d = cell_dir(fold)
    meta = json.load(open(d / "meta.json"))
    S = json.load(open(d / "result.json"))["scores"]
    b = meta["blocks"]
    fo, _, xo = load_block(d / "predictions_oos.npz")
    fc, _, xc = load_block(d / "predictions_cal.npz")
    a_o = np.asarray(xo["anchor_bar"], int)
    a_c = np.asarray(xc["anchor_bar"], int)
    assert np.max(np.abs(C[a_o] - fo.last_close)) < 0.02 and np.max(np.abs(C[a_c] - fc.last_close)) < 0.02
    assert a_o[0] == b["test"]["start"] + W and len(a_o) == b["test"]["n"]
    assert a_c[0] == b["cal"]["start"] + W and len(a_c) == b["cal"]["n"]
    a_t = b["train"]["start"] + W + np.arange(b["train"]["n"])
    steps = [int(x) for x in fo.horizon_steps]
    assert steps == [10, 15, 20]
    for a, f in ((a_o, fo), (a_c, fc)):
        yy = np.stack([C[a + s] - C[a] for s in steps], 1)
        assert np.max(np.abs(yy - f.y)) < 0.05, np.max(np.abs(yy - f.y))
    lab_o = direction_labels_np(fo.y, fo.last_close, DB)
    lab_c = direction_labels_np(fc.y, fc.last_close, DB)
    y_tr = np.stack([C[a_t + s] - C[a_t] for s in steps], 1)
    lab_t = direction_labels_np(y_tr, C[a_t], DB)
    Fo, Fc, Ft = F13[a_o], F13[a_c], F13[a_t]
    assert np.isfinite(Fo).all() and np.isfinite(Fc).all() and np.isfinite(Ft).all()
    kern = skip_kernels(d)
    SFo = skip_feats(a_o, fo.last_close, float(fo.pred_scale))
    SFc = skip_feats(a_c, fc.last_close, float(fc.pred_scale))
    Ho_, Hc_ = har_design(a_o), har_design(a_c)
    out = {"fold": fold, "run_id": d.name, "n_oos": len(a_o), "n_cal": len(a_c), "h": {}}
    for i, h in enumerate(H):
        s = steps[i]
        t_o, m_o = lab_o[h]
        t_c, m_c = lab_c[h]
        t_t, m_t = lab_t[h]
        r = {"n_masked_oos": int(m_o.sum()), "n_eff_oos": int(m_o.sum()) // s, "n_masked_cal": int(m_c.sum())}
        # --- check against result.json first
        r["auc_net_cal_prob"] = auc(t_o[m_o], fo.prob(h)[m_o])
        r["auc_stored"] = S[f"{h}/direction/auc"]
        no, nc = logit(fo.direction_prob[h]), logit(fc.direction_prob[h])
        r["auc_net_raw"] = auc(t_o[m_o], no[m_o])
        k = kern[f"direction_{h}_skip"]
        sko, skc = SFo @ k, SFc @ k
        dpo, dpc = no - sko, nc - skc
        r["auc_skip"] = auc(t_o[m_o], sko[m_o])
        r["auc_deep"] = auc(t_o[m_o], dpo[m_o])
        r["sd_skip_oos"] = float(sko.std())
        r["sd_deep_oos"] = float(dpo.std())
        r["corr_skip_deep"] = float(np.corrcoef(sko, dpo)[0, 1])
        # --- direction stacks on cal
        base = fit_lr(Fc[m_c], t_c[m_c])
        so_base, sc_base = base(Fo), base(Fc)
        st_net = fit_lr(np.column_stack([Fc, nc])[m_c], t_c[m_c])(np.column_stack([Fo, no]))
        st_deep = fit_lr(np.column_stack([Fc, dpc])[m_c], t_c[m_c])(np.column_stack([Fo, dpo]))
        st_sd = fit_lr(np.column_stack([Fc, skc, dpc])[m_c], t_c[m_c])(np.column_stack([Fo, sko, dpo]))
        net_alone = fit_lr(nc[m_c, None], t_c[m_c])(no[:, None])
        r["auc_lr13_cal"] = auc(t_o[m_o], so_base[m_o])
        r["auc_stack_net"] = auc(t_o[m_o], st_net[m_o])
        r["auc_stack_deep"] = auc(t_o[m_o], st_deep[m_o])
        r["auc_stack_skip_deep"] = auc(t_o[m_o], st_sd[m_o])
        r["auc_net_calfit"] = auc(t_o[m_o], net_alone[m_o])
        r["se_boot_stack_net_minus_lr13"] = block_boot_se(t_o[m_o], st_net[m_o], so_base[m_o], seed=abs(fold) * 10 + i)
        r["se_boot_stack_deep_minus_lr13"] = block_boot_se(t_o[m_o], st_deep[m_o], so_base[m_o], seed=abs(fold) * 10 + i + 100)
        # sensitivity: lr13 fitted on train, 2-input stack on cal
        gtr = fit_lr(Ft[m_t], t_t[m_t])
        bo_tr, bc_tr = gtr(Fo), gtr(Fc)
        st2 = fit_lr(np.column_stack([bc_tr, nc])[m_c], t_c[m_c])(np.column_stack([bo_tr, no]))
        st2d = fit_lr(np.column_stack([bc_tr, dpc])[m_c], t_c[m_c])(np.column_stack([bo_tr, dpo]))
        r["auc_lr13_train"] = auc(t_o[m_o], bo_tr[m_o])
        r["auc_stack2_train_net"] = auc(t_o[m_o], st2[m_o])
        r["auc_stack2_train_deep"] = auc(t_o[m_o], st2d[m_o])
        # partial correlations on OOS (masked)
        tt = t_o[m_o]
        r["corr_net_label"] = float(np.corrcoef(no[m_o], tt)[0, 1])
        r["pcorr_net_given_f13"] = partial_corr(tt, no[m_o], Fo[m_o])
        r["pcorr_net_given_lr13score"] = partial_corr(tt, no[m_o], so_base[m_o, None])
        r["pcorr_deep_given_f13"] = partial_corr(tt, dpo[m_o], Fo[m_o])
        r["pcorr_null_sd"] = 1 / math.sqrt(max(r["n_eff_oos"], 1))
        # --- variance (return units: v = sigma_$^2 / lc^2)
        yo, yc = fo.y[:, i] / fo.last_close, fc.y[:, i] / fc.last_close
        r2o, r2c = yo ** 2, yc ** 2
        vno = fo.sigma(h) ** 2 / fo.last_close ** 2
        vnc = fc.sigma(h) ** 2 / fc.last_close ** 2
        lvo, lvc = np.log(vno), np.log(vnc)
        tl_c = np.log(r2c + Q_RET)
        har_ols = fit_ols_log(Hc_, tl_c)
        stk_ols = fit_ols_log(np.column_stack([Hc_, lvc]), tl_c)
        vh_o, vh_c = har_ols(Ho_), har_ols(Hc_)
        vs_o = stk_ols(np.column_stack([Ho_, lvo]))
        r["sp_net"] = float(stats.spearmanr(vno, np.abs(yo)).correlation)
        r["sp_har"] = float(stats.spearmanr(vh_o, np.abs(yo)).correlation)
        r["sp_stack"] = float(stats.spearmanr(vs_o, np.abs(yo)).correlation)
        r["qlike_net_raw"] = qlike(r2o, vno)
        r["qlike_har_ols"] = qlike(r2o, vh_o)
        r["qlike_stack_ols"] = qlike(r2o, vs_o)
        har_q = fit_qlike(Hc_, r2c)
        stk_q = fit_qlike(np.column_stack([Hc_, lvc]), r2c)
        net_q = fit_qlike(lvc[:, None], r2c)  # net log-variance with a cal-fitted affine map
        vq_h = har_q(Ho_)
        vq_s = stk_q(np.column_stack([Ho_, lvo]))
        r["qlike_har_q"] = qlike(r2o, vq_h)
        r["qlike_stack_q"] = qlike(r2o, vq_s)
        r["qlike_net_q"] = qlike(r2o, net_q(lvo[:, None]))
        r["sp_stack_q"] = float(stats.spearmanr(vq_s, np.abs(yo)).correlation)
        r["sp_har_q"] = float(stats.spearmanr(vq_h, np.abs(yo)).correlation)
        # --- CRPS blend in dollars, mean 0, fitted on cal
        ydc, ydo = fc.y[:, i], fo.y[:, i]
        Vnc, Vno = fc.sigma(h) ** 2, fo.sigma(h) ** 2
        Vhc, Vho = vh_c * fc.last_close ** 2, vh_o * fo.last_close ** 2
        res = {}
        for which in ("ab", "a", "b"):
            a_, b_, _ = fit_blend(ydc, Vnc, Vhc, which)
            vo = a_ * Vno + b_ * Vho
            res[which] = (a_, b_, float(gaussian_crps(ydo, 0.0, np.sqrt(vo)).mean()))
        r["blend_a"], r["blend_b"] = res["ab"][0], res["ab"][1]
        # share of the blend's mean variance from the network (on cal)
        r["blend_net_share_cal"] = float(res["ab"][0] * Vnc.mean() / (res["ab"][0] * Vnc.mean() + res["ab"][1] * Vhc.mean()))
        r["crps_blend"] = res["ab"][2]
        r["crps_har_scaled"] = res["b"][2]
        r["crps_net_scaled"] = res["a"][2]
        r["crps_net_stored"] = float(gaussian_crps(ydo, fo.delta[h], fo.sigma(h)).mean())
        r["crps_stored"] = S[f"{h}/variance/crps"]
        r["crps_net_raw_mean0"] = float(gaussian_crps(ydo, 0.0, fo.sigma(h)).mean())
        r["crps_har_unscaled"] = float(gaussian_crps(ydo, 0.0, np.sqrt(Vho)).mean())
        # CRPS per-day block bootstrap SE of blend - har_scaled within the fold
        d_ = gaussian_crps(ydo, 0.0, np.sqrt(res["ab"][0] * Vno + res["ab"][1] * Vho)) - gaussian_crps(ydo, 0.0, np.sqrt(res["b"][1] * Vho))
        rng = np.random.default_rng(7 + i)
        n = len(d_)
        nb = int(np.ceil(n / 1440))
        bs = [d_[((rng.integers(0, n, nb)[:, None] + np.arange(1440)[None, :]).ravel() % n)[:n]].mean() for _ in range(300)]
        r["se_boot_crps_blend_minus_har"] = float(np.std(bs))
        out["h"][h] = r
    return out


PAIRS_DIR = [("auc_stack_net", "auc_lr13_cal"), ("auc_stack_deep", "auc_lr13_cal"),
             ("auc_stack_skip_deep", "auc_lr13_cal"), ("auc_stack2_train_net", "auc_lr13_train"),
             ("auc_stack2_train_deep", "auc_lr13_train"), ("auc_net_raw", "auc_lr13_cal"),
             ("auc_deep", "auc_lr13_cal"), ("auc_net_calfit", "auc_net_raw")]
PAIRS_VAR = [("sp_stack", "sp_har"), ("sp_stack_q", "sp_har_q"), ("sp_net", "sp_har"),
             ("qlike_stack_q", "qlike_har_q"), ("qlike_stack_ols", "qlike_har_ols"), ("qlike_net_q", "qlike_har_q"),
             ("crps_blend", "crps_har_scaled"), ("crps_net_scaled", "crps_har_scaled"),
             ("crps_net_stored", "crps_har_scaled")]
SINGLE = ["auc_net_raw", "auc_skip", "auc_deep", "auc_lr13_cal", "auc_stack_net", "auc_stack_deep",
          "auc_stack_skip_deep", "auc_lr13_train", "auc_stack2_train_net", "auc_stack2_train_deep",
          "corr_net_label", "pcorr_net_given_f13", "pcorr_net_given_lr13score", "pcorr_deep_given_f13",
          "pcorr_null_sd", "sd_skip_oos", "sd_deep_oos", "corr_skip_deep",
          "sp_net", "sp_har", "sp_stack", "sp_har_q", "sp_stack_q", "qlike_net_raw", "qlike_har_ols", "qlike_stack_ols",
          "qlike_har_q", "qlike_stack_q", "qlike_net_q", "crps_blend", "crps_har_scaled", "crps_net_scaled",
          "crps_net_stored", "blend_net_share_cal", "se_boot_stack_net_minus_lr13", "se_boot_stack_deep_minus_lr13",
          "se_boot_crps_blend_minus_har"]


def main():
    cells = {}
    for fo in FOLDS:
        cells[fo] = analyse(fo)
        r = cells[fo]["h"]["h1"]
        print(f"fold {fo}: h1 net {r['auc_net_raw']:.4f} (stored {r['auc_stored']:.4f}) lr13 {r['auc_lr13_cal']:.4f} "
              f"stack {r['auc_stack_net']:.4f} deep-stack {r['auc_stack_deep']:.4f} | sp net {r['sp_net']:.3f} har {r['sp_har']:.3f} "
              f"stack {r['sp_stack']:.3f} | crps blend {r['crps_blend']:.3f} har {r['crps_har_scaled']:.3f} a-share {r['blend_net_share_cal']:.2f}",
              flush=True)
    chk = max(abs(c["h"][h]["auc_net_cal_prob"] - c["h"][h]["auc_stored"]) for c in cells.values() for h in H)
    chk_raw = max(abs(c["h"][h]["auc_net_raw"] - c["h"][h]["auc_stored"]) for c in cells.values() for h in H)
    chk_crps = max(abs(c["h"][h]["crps_net_stored"] - c["h"][h]["crps_stored"]) for c in cells.values() for h in H)
    summ = {"max_abs_auc_diff_vs_result_json": chk, "max_abs_rawauc_diff_vs_result_json": chk_raw,
            "max_abs_crps_diff_vs_result_json": chk_crps, "cells": cells, "mean_dev": {}, "paired_dev": {}, "test_fold": {}}
    for h in H:
        for k in SINGLE:
            summ["mean_dev"][f"{h}/{k}"] = tci([cells[f]["h"][h][k] for f in DEV])
            summ["test_fold"][f"{h}/{k}"] = cells[-1]["h"][h][k]
        for a, bb in PAIRS_DIR + PAIRS_VAR:
            summ["paired_dev"][f"{h}/{a} - {bb}"] = tci([cells[f]["h"][h][a] - cells[f]["h"][h][bb] for f in DEV])
            summ["test_fold"][f"{h}/{a} - {bb}"] = cells[-1]["h"][h][a] - cells[-1]["h"][h][bb]
        # relative CRPS skill of the blend vs scaled HAR
        summ["paired_dev"][f"{h}/crpss_blend_vs_har"] = tci([1 - cells[f]["h"][h]["crps_blend"] / cells[f]["h"][h]["crps_har_scaled"] for f in DEV])
        summ["test_fold"][f"{h}/crpss_blend_vs_har"] = 1 - cells[-1]["h"][h]["crps_blend"] / cells[-1]["h"][h]["crps_har_scaled"]
    json.dump(summ, open(OUT / "summary_stacking.json", "w"), indent=1, default=float)
    L = [f"max |AUC recomputed (calibrated prob, scorer labels, 5 bps mask) - result.json| = {chk:.2e}; raw-logit AUC {chk_raw:.2e}; "
         f"CRPS {chk_crps:.2e}", ""]
    L.append("Means over dev folds -10..-2 (n=9, 95% t, 8 df): mean [lo, hi]   | fold -1 (test, shown only)")
    for k, v in summ["mean_dev"].items():
        L.append(f"  {k:40s} {v['mean']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}]   | {summ['test_fold'][k]:+.5f}")
    L.append("")
    L.append("Paired over dev folds (n=9): mean [lo, hi] p n_pos/9   | fold -1")
    for k, v in summ["paired_dev"].items():
        L.append(f"  {k:46s} {v['mean']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}] p={v['p']:.3f} {v['n_pos']}/9   | {summ['test_fold'][k]:+.5f}")
    L.append("")
    L.append("Per fold h0/h1/h2: stack_net-lr13 | stack_deep-lr13 | pcorr_net|f13 | sp_stack-sp_har | qlike_stack_q-har_q | crps_blend-har | net share")
    for f, c in cells.items():
        row = []
        for key in (("auc_stack_net", "auc_lr13_cal"), ("auc_stack_deep", "auc_lr13_cal"), ("pcorr_net_given_f13", None),
                    ("sp_stack", "sp_har"), ("qlike_stack_q", "qlike_har_q"), ("crps_blend", "crps_har_scaled"),
                    ("blend_net_share_cal", None)):
            vals = [c["h"][h][key[0]] - (c["h"][h][key[1]] if key[1] else 0) for h in H]
            row.append("/".join(f"{x:+.4f}" for x in vals))
        L.append(f"  f{f:>3}: " + " | ".join(row))
    (OUT / "summary_stacking.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
