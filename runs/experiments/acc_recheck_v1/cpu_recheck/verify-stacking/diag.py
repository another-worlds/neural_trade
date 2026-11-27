"""Diagnostics on the 10 control folds, h1: is there ANY incremental information in the network logit?

(1) in-cal gain: stack vs f13 both fitted and scored on cal (cal is out-of-sample for the network);
(2) oos 2-fold blocked CV: [f13 logit (cal fit), net logit] stacked on one half of oos, scored on the other;
(3) residual AUC: net logit residualised on the 13 features (OLS on cal), AUC on oos;
(4) Spearman between the network logit and the f13 logit on oos.
"""
import os
import sys

import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stack as S  # noqa: E402
from cells import cap_cells, lp_cells  # noqa: E402


def tci(x):
    x = np.asarray(x, float)
    m, s = x.mean(), x.std(ddof=1)
    h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x))
    return f"{m:+.4f} [{m - h:+.4f}, {m + h:+.4f}] (n_pos={int((x > 0).sum())}/{len(x)})"


cells = {**cap_cells("control"), **lp_cells("control")}
res = {k: [] for k in ("cal_gain", "cv_gain", "resid_auc", "rho_net_f13", "coef_z_cal")}
for name, d in cells.items():
    zc = np.load(os.path.join(d, "predictions_cal.npz"))
    zo = np.load(os.path.join(d, "predictions_oos.npz"))
    ac, ao = zc["extra__anchor_bar"], zo["extra__anchor_bar"]
    Fc, Fo = S.feats13(ac), S.feats13(ao)
    labc, mc = S.labels(zc["y"][:, 1], zc["last_close"])
    labo, mo = S.labels(zo["y"][:, 1], zo["last_close"])
    nc, no = S.logit(zc["direction_prob__h1"]), S.logit(zo["direction_prob__h1"])
    g = S.fit_lr(Fc[mc], labc[mc])
    gs = S.fit_lr(np.column_stack([Fc, nc])[mc], labc[mc])
    cal_gain = roc_auc_score(labc[mc], gs(np.column_stack([Fc, nc]))[mc]) - roc_auc_score(labc[mc], g(Fc)[mc])
    # oos blocked 2-fold CV of the 2-input stack
    bo = g(Fo)
    n = len(ao)
    half = np.arange(n) < n // 2
    gains = []
    for tr in (half, ~half):
        te = ~tr
        # purge 20 bars at the boundary
        idx = np.arange(n)
        te = te & (np.abs(idx - n // 2) > 20)
        trm, tem = tr & mo, te & mo
        st = S.fit_lr(np.column_stack([bo, no])[trm], labo[trm])
        gains.append(roc_auc_score(labo[tem], st(np.column_stack([bo, no]))[tem]) - roc_auc_score(labo[tem], bo[tem]))
    cv_gain = float(np.mean(gains))
    # residualised network logit
    ols = LinearRegression().fit(Fc, nc)
    resid_o = no - ols.predict(Fo)
    resid_auc = roc_auc_score(labo[mo], resid_o[mo])
    rho = stats.spearmanr(no[mo], bo[mo]).correlation
    # z of the network coefficient on cal (iid standard error: optimistic; overlapping labels)
    from sklearn.linear_model import LogisticRegression
    Xs = np.column_stack([Fc, nc])[mc]
    Xs = (Xs - Xs.mean(0)) / Xs.std(0)
    lr = LogisticRegression(C=1e6, max_iter=5000).fit(Xs, labc[mc])
    Xa = np.column_stack([np.ones(len(Xs)), Xs])
    pp = lr.predict_proba(Xs)[:, 1]
    cov = np.linalg.inv(Xa.T @ (Xa * (pp * (1 - pp))[:, None]))
    beta = lr.coef_[0][-1]
    se = np.sqrt(cov[-1, -1])
    z = beta / se / np.sqrt(15)   # crude overlap correction (n_eff = N // 15)
    for k, v in zip(res, (cal_gain, cv_gain, resid_auc - 0.5, rho, z)):
        res[k].append(v)
    print(f"{name}: in-cal gain {cal_gain:+.4f}  oos-CV gain {cv_gain:+.4f}  resid AUC {resid_auc:.4f}  "
          f"rho(net,f13) {rho:+.3f}  net coef z(cal, /sqrt15) {z:+.2f}", flush=True)
for k, v in res.items():
    print(k, tci(v))
