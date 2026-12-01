"""NT-321 (1): CPU screen of a precomputed EMA bank on Binance BTC/USDT, acc_recheck_v1 part B blocks (9 dev folds).

Question (the owner's idea, 2026-12-01): do warm EMA features, computed once over the whole history, carry information
beyond the HAR baseline, and does warmth matter compared with what today's 60-bar window can compute?

Fixed before any result (NT-321 acceptance 1):
- Blocks: the 9 dev folds -10..-2 of runs/scenarios/acc_recheck_binance (meta.json), anchors = block start + 59; each
  model is fitted on the fold's training block (43,200 anchors) and scored on its OOS block (14,851). Fold -1 (test)
  is not computed.
- Horizon 15 bars (h1). Targets: direction (5 bps mask), end_k1, path_k1, big20 (definitions of acc_recheck_v1 6.3).
- Base model: logistic regression (C=1, standardised) on the HAR features (log RV 15/60/240/1440, UTC hour sin/cos,
  weekend); for direction the base adds the scale-free contrarian -r15 / (sigma sqrt 15).
- Bank: EMAs of the close on a log grid (x1.2, 2..4,000 bars, 43 periods) computed causally over the whole file.
  Feature = (log close - log EMA_p) / (sigma_t sqrt p), sigma_t = trailing 60-bar RV (clipped to +-10).
  Groups added to the base: SW short periods <= 60 warm; LW long periods 60 < p <= 4,000 warm; LC the same long periods
  computed inside the 60-bar window as today's network does (cold start at the window's first bar); VW log EMA of r^2
  at the long periods relative to sigma_t^2 (warm); NOISE as many random columns as LW (control).
- Pass rule: mean paired AUC difference (group - base) over the 9 folds >= +0.005 and the 95% t-interval above 0.
  Tries: 4 targets x 5 groups = 20 comparisons; Holm-adjusted p-values are reported beside the raw ones.
CPU, a few minutes:  PYTHONPATH=<checkout>/src python runs/experiments/nt321_bank_screen/bank_screen.py
"""
import glob
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CSV = REPO.parent / "nt_fwd_data" / "BTCUSDT_1m_2025-10_onward.csv"
CELLS = REPO / "runs" / "scenarios" / "acc_recheck_binance"
DEV = [-10, -9, -8, -7, -6, -5, -4, -3, -2]
W, S, DB = 59, 15, 5e-4

df = pd.read_csv(CSV)
C = df["close"].to_numpy(float)
HI, LO = df["high"].to_numpy(float), df["low"].to_numpy(float)
TS = pd.to_datetime(df["timestamp"])
N = len(C)
lc = np.log(C)
r1 = np.concatenate([[0.0], np.diff(lc)])


def roll_mean(x, k):
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[k - 1:] = (cs[k:] - cs[:-k]) / k
    return out


RV = {k: roll_mean(r1 ** 2, k) for k in (15, 60, 240, 1440)}
SIG = np.sqrt(RV[60])
HARX = np.column_stack([np.log(RV[k] + 1e-14) for k in (15, 60, 240, 1440)]
                       + [np.sin(2 * np.pi * TS.dt.hour.to_numpy() / 24), np.cos(2 * np.pi * TS.dt.hour.to_numpy() / 24),
                          (TS.dt.dayofweek.to_numpy() >= 5).astype(float)])
ret15 = lc - np.concatenate([np.full(15, np.nan), lc[:-15]])
CONTR = -ret15 / (SIG * math.sqrt(15) + 1e-12)

# --- the bank ------------------------------------------------------------------------------------------------------
GRID = 2.0 * 1.2 ** np.arange(0, 46)
GRID = GRID[GRID <= 4000.0]
SHORT, LONG = GRID[GRID <= 60.0], GRID[GRID > 60.0]


def ema_full(x, p):
    return pd.Series(x).ewm(alpha=2.0 / (p + 1.0), adjust=False).mean().to_numpy()


def dist(e, p):
    return np.clip((lc - np.log(e)) / (SIG * np.sqrt(p) + 1e-12), -10, 10)


feat = {"SW": [], "LW": [], "LC": [], "VW": []}
for p in GRID:

    e = ema_full(C, p)
    if p <= 60.0:
        feat["SW"].append(dist(e, p))
    else:
        feat["LW"].append(dist(e, p))
        a = 2.0 / (p + 1.0)
        d59 = (1.0 - a) ** 59
        e_lag, x_lag = np.concatenate([np.full(59, np.nan), e[:-59]]), np.concatenate([np.full(59, np.nan), C[:-59]])
        feat["LC"].append(dist(e - d59 * (e_lag - x_lag), p))      # the EMA restarted at the window's first bar
        feat["VW"].append(np.log(ema_full(r1 ** 2, p) + 1e-14) - np.log(SIG ** 2 + 1e-14))
feat = {k: np.column_stack(v) for k, v in feat.items()}
rng = np.random.default_rng(321)
feat["NOISE"] = rng.standard_normal((N, feat["LW"].shape[1]))
GROUPS = ["SW", "LW", "LC", "VW", "NOISE"]

# --- targets ---------------------------------------------------------------------------------------------------------
rend = np.full(N, np.nan)
rend[:-S] = C[S:] / C[:-S] - 1.0
fmax = pd.Series(HI).rolling(S).max().to_numpy()
fmin = pd.Series(LO).rolling(S).min().to_numpy()
fwd_hi, fwd_lo = np.full(N, np.nan), np.full(N, np.nan)
fwd_hi[:-S], fwd_lo[:-S] = fmax[S:], fmin[S:]
exc = np.maximum(fwd_hi / C - 1.0, 1.0 - fwd_lo / C)
thr = SIG * math.sqrt(S)
TARG = {"direction": rend > 0, "end_k1": np.abs(rend) > thr, "path_k1": exc > thr, "big20": np.abs(rend) > 20e-4}
MASK = {"direction": np.abs(rend) >= DB}


def fit_lr(X, y):
    ok = np.all(np.isfinite(X), 1)
    sc = StandardScaler().fit(X[ok])
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[ok]), y[ok])
    return lambda Z: lr.decision_function(sc.transform(np.nan_to_num(Z)))


def auc(y, s):
    return float(roc_auc_score(y, s))


rows = {}
for fold in DEV:
    d = [x for x in glob.glob(str(CELLS / f"*control__f{fold}__s0*")) if (Path(x) / "meta.json").exists()][0]
    b = json.load(open(Path(d) / "meta.json", encoding="utf-8"))["blocks"]
    a_t = b["train"]["start"] + W + np.arange(b["train"]["n"])
    a_o = b["test"]["start"] + W + np.arange(b["test"]["n"])
    assert a_t[-1] + S < b["test"]["start"], "a training label reaches the OOS block"
    for tn, T in TARG.items():
        m_t = MASK.get(tn, np.ones(N, bool))[a_t]
        m_o = MASK.get(tn, np.ones(N, bool))[a_o]
        base = np.column_stack([HARX, CONTR]) if tn == "direction" else HARX
        yt, yo = T[a_t][m_t].astype(int), T[a_o][m_o]
        r = {"base": auc(yo, fit_lr(base[a_t][m_t], yt)(base[a_o][m_o])), "rate_oos": float(yo.mean())}
        for g in GROUPS:
            X = np.column_stack([base, feat[g]])
            r[g] = auc(yo, fit_lr(X[a_t][m_t], yt)(X[a_o][m_o]))
        rows.setdefault(tn, {})[fold] = r
        print(fold, tn, {k: round(v, 4) for k, v in r.items()}, flush=True)

# --- paired statistics ---------------------------------------------------------------------------------------------------
res, pvals = {}, []
for tn, per in rows.items():
    res[tn] = {"base_mean": float(np.mean([per[f]["base"] for f in DEV]))}
    for g in GROUPS:
        dlt = np.array([per[f][g] - per[f]["base"] for f in DEV])
        m, sd, n = dlt.mean(), dlt.std(ddof=1), len(dlt)
        half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
        t = m / (sd / math.sqrt(n)) if sd > 0 else float("inf")
        p = float(2 * stats.t.sf(abs(t), n - 1))
        res[tn][g] = {"mean": float(m), "lo": float(m - half), "hi": float(m + half), "t": float(t), "p": p,
                      "positive_folds": int((dlt > 0).sum()), "pass": bool(m >= 0.005 and m - half > 0)}
        pvals.append((p, tn, g))
pvals.sort()
k = len(pvals)
for i, (p, tn, g) in enumerate(pvals):  # Holm step-down
    res[tn][g]["p_holm"] = float(min(1.0, max((k - j) * pvals[j][0] for j in range(i + 1))))
# long-period warm vs cold, directly
for tn, per in rows.items():
    dlt = np.array([per[f]["LW"] - per[f]["LC"] for f in DEV])
    m, sd = dlt.mean(), dlt.std(ddof=1)
    half = stats.t.ppf(0.975, len(dlt) - 1) * sd / math.sqrt(len(dlt))
    res[tn]["LW_minus_LC"] = {"mean": float(m), "lo": float(m - half), "hi": float(m + half)}

out = {"grid": [round(float(p), 2) for p in GRID], "n_short": int(len(SHORT)), "n_long": int(len(LONG)), "folds": DEV,
       "horizon": S, "per_fold": rows, "paired": res, "tries": k}
json.dump(out, open(HERE / "summary.json", "w", encoding="utf-8"), indent=1)
lines = [f"grid x1.2, {len(GRID)} periods ({len(SHORT)} <= 60, {len(LONG)} long); h = {S} bars; 9 dev folds; {k} comparisons"]
for tn in TARG:
    lines.append(f"\n{tn}: base AUC {res[tn]['base_mean']:.4f}")
    for g in GROUPS:
        v = res[tn][g]
        lines.append(f"  +{g:5s} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] t {v['t']:+.2f} p {v['p']:.3f} "
                     f"Holm {v['p_holm']:.3f} folds>0 {v['positive_folds']}/9 {'PASS' if v['pass'] else '-'}")
    w = res[tn]["LW_minus_LC"]
    lines.append(f"  warm minus cold (long periods) {w['mean']:+.4f} [{w['lo']:+.4f}, {w['hi']:+.4f}]")
txt = "\n".join(lines)
(HERE / "result.txt").write_text(txt, encoding="utf-8")
print(txt)
