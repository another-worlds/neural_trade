"""Independent re-check: does the network logit / log-variance add OOS information over simple baselines?

For each stored cell: features built from the long file at each anchor bar (verified alignment), models
fitted on the cal block, scored on the oos (dev) block. Output: per-fold rows (JSON) for later aggregation.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cells import cap_cells, lp_cells  # noqa: E402

D = np.load(os.path.join(HERE, "long_ohlcv.npz"))
C, HI, LO, V = D["c"], D["h"], D["l"], D["v"]
LOGC = np.log(C)
LR = np.concatenate([[0.0], np.diff(LOGC)])
DC = np.concatenate([[0.0], np.diff(C)])
HSTEPS = (10, 15, 20)
DEADBAND = 5e-4
EPS = 1e-12


def roll_mean(x, w):
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[w - 1:] = (cs[w:] - cs[:-w]) / w
    return out


# rolling quantities over the whole file (once)
print("rolling...", flush=True)
M1 = {w: roll_mean(LR, w) for w in (10, 60, 1440)}
M2 = {w: roll_mean(LR ** 2, w) for w in (10, 60, 1440)}
SIG = {w: np.sqrt(np.maximum(M2[w] - M1[w] ** 2, 0.0)) + 1e-9 for w in (10, 60, 1440)}
VM60 = roll_mean(V, 60)
RVD = {w: roll_mean(DC ** 2, w) for w in (15, 60, 240, 1440)}   # dollar realized variance (HAR)
RV_LR = {w: roll_mean(LR ** 2, w) for w in (15, 60, 240, 1440)}
print("done", flush=True)

LAGS13 = (1, 2, 3, 5, 10, 15, 20, 30, 60)


def feats13(a):
    """13 scale-free last-bar features at anchor bars a."""
    s60 = SIG[60][a]
    cols = [(LOGC[a] - LOGC[a - k]) / (s60 * np.sqrt(k)) for k in LAGS13]
    cols.append(np.log(SIG[10][a] / s60))
    cols.append(np.log(s60 / SIG[1440][a]))
    rng = HI[a] - LO[a]
    cols.append(np.where(rng > 0, (C[a] - LO[a]) / np.where(rng > 0, rng, 1.0), 0.5))
    cols.append(np.log((V[a] + 1e-8) / (VM60[a] + 1e-8)))
    return np.stack(cols, 1)


def feats_lags8(a):
    """The repo's logreg_lags features rebuilt from the 60-close window ending at a."""
    cols = [LOGC[a] - LOGC[a - min(k, 59)] for k in (1, 5, 10, 15, 20, 30, 59)]
    W = np.stack([LOGC[a - 59 + j] for j in range(60)], 1)
    cols.append(np.std(np.diff(W, axis=1), axis=1))
    return np.stack(cols, 1)


def har_dollar(a):
    return np.stack([np.log(RVD[w][a] + 1e-6) for w in (15, 60, 240, 1440)], 1)


def har_ext(a):
    """HAR (dollar) + hour-of-day cyclic + log volume mean + last |15-bar move|."""
    base = har_dollar(a)
    ts = D["ts"][a]
    hod = (ts % 1440) / 1440.0 * 2 * np.pi
    extra = [np.sin(hod), np.cos(hod), np.sin(2 * hod), np.cos(2 * hod), np.log(VM60[a] + 1e-6),
             np.log(np.abs(C[a] - C[a - 15]) + 1.0)]
    return np.concatenate([base, np.stack(extra, 1)], 1)


def labels(y, lc):
    r = y / lc
    return (r > DEADBAND).astype(int), np.abs(r) > DEADBAND


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_lr(Xtr, ytr):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(Xtr), ytr)
    return lambda X: m.decision_function(sc.transform(X))


def fit_ols(Xtr, ytr):
    sc = StandardScaler().fit(Xtr)
    m = LinearRegression().fit(sc.transform(Xtr), ytr)
    return lambda X: m.predict(sc.transform(X))


def block_boot_auc_diff(lab, s_a, s_b, nblk=240, B=300, seed=0):
    """Circular block bootstrap of AUC(s_a) - AUC(s_b) over contiguous bar blocks (labels already masked:
    the index arrays keep the bar order)."""
    rng = np.random.default_rng(seed)
    n = len(lab)
    nb = int(np.ceil(n / nblk))
    out = np.empty(B)
    for b in range(B):
        starts = rng.integers(0, n, nb)
        idx = (starts[:, None] + np.arange(nblk)[None, :]).ravel() % n
        idx = idx[:n]
        lb = lab[idx]
        if lb.min() == lb.max():
            out[b] = np.nan
            continue
        out[b] = roc_auc_score(lb, s_a[idx]) - roc_auc_score(lb, s_b[idx])
    return np.nanstd(out)


def one_cell(name, d):
    zc = np.load(os.path.join(d, "predictions_cal.npz"))
    zo = np.load(os.path.join(d, "predictions_oos.npz"))
    ac, ao = zc["extra__anchor_bar"], zo["extra__anchor_bar"]
    assert np.allclose(C[ac], zc["last_close"]) and np.allclose(C[ao], zo["last_close"])
    meta = json.load(open(os.path.join(d, "meta.json")))
    blocks = meta["blocks"]
    off = int(ac[0] - zc["extra__sequence_index"][0])
    a_tr = off + np.arange(blocks["train"]["start"], blocks["train"]["stop"])
    a_va = off + np.arange(blocks["val"]["start"], blocks["val"]["stop"])
    a_trva = np.concatenate([a_tr, a_va])
    y_trva = np.stack([C[a_trva + h] - C[a_trva] for h in HSTEPS], 1)
    row = {"cell": name, "dir": os.path.basename(d), "n_oos": int(len(ao)), "n_cal": int(len(ac)),
           "oos_last_ts": str(zo["extra__anchor_timestamp"][-1])}
    F13c, F13o, F13tv = feats13(ac), feats13(ao), feats13(a_trva)
    L8c, L8o, L8tr = feats_lags8(ac), feats_lags8(ao), feats_lags8(a_tr)
    assert np.isfinite(F13c).all() and np.isfinite(F13o).all() and np.isfinite(F13tv).all()
    for i, hk in enumerate(("h0", "h1", "h2")):
        labc, mc = labels(zc["y"][:, i], zc["last_close"])
        labo, mo = labels(zo["y"][:, i], zo["last_close"])
        nc, no = logit(zc[f"direction_prob__{hk}"]), logit(zo[f"direction_prob__{hk}"])
        r = {}
        r["net"] = roc_auc_score(labo[mo], no[mo])
        # (A) 13 features fitted on cal vs 13 + network logit fitted on cal
        base = fit_lr(F13c[mc], labc[mc])(F13o)
        stk = fit_lr(np.column_stack([F13c, nc])[mc], labc[mc])(np.column_stack([F13o, no]))
        r["f13_cal"] = roc_auc_score(labo[mo], base[mo])
        r["stack13_cal"] = roc_auc_score(labo[mo], stk[mo])
        r["se_stack13_minus_f13"] = block_boot_auc_diff(labo[mo], stk[mo], base[mo], seed=i)
        r["se_net_minus_f13"] = block_boot_auc_diff(labo[mo], no[mo], base[mo], seed=10 + i)
        # (B) 13 features fitted on train+val, then a 2-input stack [base logit, net logit] fitted on cal
        labtv, mtv = labels(y_trva[:, i], C[a_trva])
        g = fit_lr(F13tv[mtv], labtv[mtv])
        bc, bo = g(F13c), g(F13o)
        stk2 = fit_lr(np.column_stack([bc, nc])[mc], labc[mc])(np.column_stack([bo, no]))
        r["f13_trva"] = roc_auc_score(labo[mo], bo[mo])
        r["stack2_trva"] = roc_auc_score(labo[mo], stk2[mo])
        # (C) the repo's 8 lag features: fitted on train (= logreg_lags) and on cal; stacks on cal
        y_tr = np.stack([C[a_tr + h] - C[a_tr] for h in HSTEPS], 1)
        labtr, mtr = labels(y_tr[:, i], C[a_tr])
        g8 = fit_lr(L8tr[mtr], labtr[mtr])
        r["lags8_train_repro"] = roc_auc_score(labo[mo], g8(L8o)[mo])
        b8 = fit_lr(L8c[mc], labc[mc])(L8o)
        s8 = fit_lr(np.column_stack([L8c, nc])[mc], labc[mc])(np.column_stack([L8o, no]))
        r["lags8_cal"] = roc_auc_score(labo[mo], b8[mo])
        r["stack8_cal"] = roc_auc_score(labo[mo], s8[mo])
        r["n_masked_oos"] = int(mo.sum())
        row[f"dir_{hk}"] = r
        # variance: Spearman(pred, y^2) on oos
        yc2, yo2 = zc["y"][:, i] ** 2, zo["y"][:, i] ** 2
        q = (0.1 * np.median(np.abs(zc["y"][:, i])) + 0.5) ** 2
        tc = np.log(yc2 + q)
        lvc = np.log(zc[f"variance_scaled__{hk}"] + EPS)
        lvo = np.log(zo[f"variance_scaled__{hk}"] + EPS)
        Hc, Ho = har_dollar(ac), har_dollar(ao)
        Ec, Eo = har_ext(ac), har_ext(ao)
        v = {}
        v["net"] = spearmanr(lvo, yo2).correlation
        # stored metric uses (y - served delta)^2
        v["net_err2_served"] = spearmanr(lvo, (zo["y"][:, i] - zo[f"delta__{hk}"]) ** 2).correlation
        ph = fit_ols(Hc, tc)(Ho)
        ps = fit_ols(np.column_stack([Hc, lvc]), tc)(np.column_stack([Ho, lvo]))
        pe = fit_ols(Ec, tc)(Eo)
        pes = fit_ols(np.column_stack([Ec, lvc]), tc)(np.column_stack([Eo, lvo]))
        v["har"] = spearmanr(ph, yo2).correlation
        v["stack_har"] = spearmanr(ps, yo2).correlation
        v["har_ext"] = spearmanr(pe, yo2).correlation
        v["stack_har_ext"] = spearmanr(pes, yo2).correlation
        v["rv15_raw"] = spearmanr(Ho[:, 0], yo2).correlation
        row[f"var_{hk}"] = v
    return row


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "control"
    sets = {"control": {**cap_cells("control"), **lp_cells("control")},
            "cap_gru_small": cap_cells("gru_small"), "cap_linear_indicators": cap_cells("linear_indicators"),
            "lp_ece0": lp_cells("ece0"), "lp_ece0_vol0": lp_cells("ece0_vol0")}
    rows = []
    for name, d in sets[which].items():
        row = one_cell(name, d)
        r = row["dir_h1"]
        print(f"{which} {name}: net {r['net']:.4f} f13 {r['f13_cal']:.4f} stack13 {r['stack13_cal']:.4f} "
              f"d={r['stack13_cal'] - r['f13_cal']:+.4f}(se {r['se_stack13_minus_f13']:.4f}) "
              f"lags8repro {r['lags8_train_repro']:.4f} | var net {row['var_h1']['net']:.4f} "
              f"har {row['var_h1']['har']:.4f} stack {row['var_h1']['stack_har']:.4f}", flush=True)
        rows.append(row)
    json.dump(rows, open(os.path.join(HERE, f"rows_{which}.json"), "w"), indent=1)
