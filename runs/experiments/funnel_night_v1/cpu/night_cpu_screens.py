"""funnel_night_v1, stage 1 (CPU screens, D-072). Two questions on the 9 Binance dev folds of acc_recheck_v1 part B
(h = 15 bars), each against the HAR base of acc_recheck_v1 6.3 (plus the scale-free contrarian for direction):

  S1a  regime keys for the anchor: hour x weekend (48 one-hot), day of week (7), |stretch| at 60/240/1440 bars,
       RV regime log(RV60/RV1440) and log(RV15/RV240), the 15- and 60-bar range relative to sigma (tactical H97).
  S1b  textbook indicators, 14 families at textbook periods, scale-free and warm (computed over the whole file):
       RSI14, MACD(12,26) line and hist(9), Bollinger %b and bandwidth (20, 2), Stochastic %K14 / %D3, Williams %R14,
       ATR14, ADX14 and DI difference, CCI20, MFI14, OBV 20-bar slope, Donchian position 20, Keltner position 20,
       VWAP-60 distance, EMA distances 5 / 10 / 30.
  S1ab both together.

Fixed before running (the funnel's stage-1 rule, as NT-321): a group passes if the mean paired AUC difference over
the 9 folds is at least +0.005 and the 95% t-interval is above 0; Holm over all comparisons is reported. Logistic
(C = 1, standardised) and sklearn HistGradientBoosting (each against its own base). Training block -> OOS block per
fold; fold -1 is not computed. Threads are limited (OMP_NUM_THREADS) so the GPU run next to it is not starved.
"""
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
CSV = REPO.parent / "nt_fwd_data" / "BTCUSDT_1m_2025-10_onward.csv"
CELLS = REPO / "runs" / "scenarios" / "acc_recheck_binance"
DEV = [-10, -9, -8, -7, -6, -5, -4, -3, -2]
W, S, DB = 59, 15, 5e-4
assert os.environ.get("OMP_NUM_THREADS"), "set OMP_NUM_THREADS (the GPU run needs the CPU too)"

df = pd.read_csv(CSV)
O, H, L, C, V = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
TS = pd.to_datetime(df["timestamp"])
N = len(C)
lc = np.log(C)
r1 = np.concatenate([[0.0], np.diff(lc)])


def roll_mean(x, k):
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[k - 1:] = (cs[k:] - cs[:-k]) / k
    return out


def ema(x, p, alpha=None):
    return pd.Series(x).ewm(alpha=alpha if alpha else 2.0 / (p + 1.0), adjust=False).mean().to_numpy()


def roll(x, k, f):
    return getattr(pd.Series(x).rolling(k), f)().to_numpy()


RV = {k: roll_mean(r1 ** 2, k) for k in (15, 60, 240, 1440)}
SIG = np.sqrt(RV[60])
hour, dow = TS.dt.hour.to_numpy(), TS.dt.dayofweek.to_numpy()
wkend = (dow >= 5).astype(float)
HARX = np.column_stack([np.log(RV[k] + 1e-14) for k in (15, 60, 240, 1440)]
                       + [np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24), wkend])
ret15 = lc - np.concatenate([np.full(15, np.nan), lc[:-15]])
CONTR = -ret15 / (SIG * math.sqrt(15) + 1e-12)
eps = 1e-12

# --- S1a: regime keys ---------------------------------------------------------------------------------------------
hw = np.zeros((N, 48))
hw[np.arange(N), hour + 24 * (dow >= 5)] = 1.0
dw = np.zeros((N, 7))
dw[np.arange(N), dow] = 1.0
stretch = [np.abs(lc - np.log(ema(C, p))) / (SIG * np.sqrt(p) + eps) for p in (60, 240, 1440)]
regime = [np.log(RV[60] + 1e-14) - np.log(RV[1440] + 1e-14), np.log(RV[15] + 1e-14) - np.log(RV[240] + 1e-14)]
rng15 = np.log(roll(H, 15, "max") / roll(L, 15, "min")) / (SIG * np.sqrt(15) + eps)
rng60 = np.log(roll(H, 60, "max") / roll(L, 60, "min")) / (SIG * np.sqrt(60) + eps)
S1A = np.column_stack([hw, dw] + stretch + regime + [rng15, rng60])

# --- S1b: textbook indicators (warm, scale-free) -------------------------------------------------------------------
d = np.diff(C, prepend=C[0])
up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
rsi = 100 - 100 / (1 + ema(up, 0, 1 / 14) / (ema(dn, 0, 1 / 14) + eps))
macd = ema(C, 12) - ema(C, 26)
macd_h = macd - ema(macd, 9)
ma20, sd20 = roll(C, 20, "mean"), roll(C, 20, "std")
bb_b = (C - (ma20 - 2 * sd20)) / (4 * sd20 + eps)
bb_w = 4 * sd20 / (C * SIG * np.sqrt(20) + eps)
lo14, hi14 = roll(L, 14, "min"), roll(H, 14, "max")
stk = (C - lo14) / (hi14 - lo14 + eps)
std3 = roll(stk, 3, "mean")
wr = (hi14 - C) / (hi14 - lo14 + eps)
pc = np.concatenate([[C[0]], C[:-1]])
tr = np.maximum(H - L, np.maximum(np.abs(H - pc), np.abs(L - pc)))
atr14 = ema(tr, 0, 1 / 14)
upm, dnm = np.diff(H, prepend=H[0]), -np.diff(L, prepend=L[0])
pdm, mdm = np.where((upm > dnm) & (upm > 0), upm, 0.0), np.where((dnm > upm) & (dnm > 0), dnm, 0.0)
pdi, mdi = 100 * ema(pdm, 0, 1 / 14) / (atr14 + eps), 100 * ema(mdm, 0, 1 / 14) / (atr14 + eps)
adx = ema(100 * np.abs(pdi - mdi) / (pdi + mdi + eps), 0, 1 / 14)
tp = (H + L + C) / 3
cci = (tp - roll(tp, 20, "mean")) / (0.015 * pd.Series(tp).rolling(20).apply(lambda a: np.mean(np.abs(a - a.mean())), raw=True).to_numpy() + eps)
mf = tp * V
pmf = roll(np.where(np.diff(tp, prepend=tp[0]) > 0, mf, 0.0), 14, "sum")
nmf = roll(np.where(np.diff(tp, prepend=tp[0]) < 0, mf, 0.0), 14, "sum")
mfi = 100 - 100 / (1 + pmf / (nmf + eps))
obv = np.cumsum(np.sign(d) * V)
obv_s = (obv - np.concatenate([np.full(20, np.nan), obv[:-20]])) / (roll(V, 20, "sum") + eps)
don = (C - roll(L, 20, "min")) / (roll(H, 20, "max") - roll(L, 20, "min") + eps)
kel = (C - ema(C, 20)) / (2 * ema(tr, 20) + eps)
vwap = roll(tp * V, 60, "sum") / (roll(V, 60, "sum") + eps)
vw_d = (lc - np.log(vwap + eps)) / (SIG * np.sqrt(60) + eps)
emad = [(lc - np.log(ema(C, p))) / (SIG * np.sqrt(p) + eps) for p in (5, 10, 30)]
S1B = np.column_stack([(rsi - 50) / 50, macd / (C * SIG + eps), macd_h / (C * SIG + eps), bb_b, bb_w, stk, std3, wr,
                       atr14 / (C * SIG + eps), adx / 100, (pdi - mdi) / 100, cci / 100, mfi / 100 - 0.5, obv_s, don,
                       kel, vw_d] + emad)
S1A, S1B = np.clip(np.nan_to_num(S1A, posinf=0, neginf=0), -50, 50), np.clip(np.nan_to_num(S1B, posinf=0, neginf=0), -50, 50)
GROUPS = {"S1a_keys": S1A, "S1b_ind": S1B, "S1ab": np.column_stack([S1A, S1B])}

# --- targets (acc_recheck_v1 6.3 definitions) ------------------------------------------------------------------------
rend = np.full(N, np.nan)
rend[:-S] = C[S:] / C[:-S] - 1.0
fh, fl = np.full(N, np.nan), np.full(N, np.nan)
fh[:-S], fl[:-S] = roll(H, S, "max")[S:], roll(L, S, "min")[S:]
exc = np.maximum(fh / C - 1.0, 1.0 - fl / C)
thr = SIG * math.sqrt(S)
TARG = {"direction": rend > 0, "end_k1": np.abs(rend) > thr, "path_k1": exc > thr, "big20": np.abs(rend) > 20e-4}
MASK = {"direction": np.abs(rend) >= DB}


def fit_lr(X, y):
    ok = np.all(np.isfinite(X), 1)
    sc = StandardScaler().fit(X[ok])
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[ok]), y[ok])
    return lambda Z: lr.decision_function(sc.transform(np.nan_to_num(Z)))


def fit_gbm(X, y):
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                                       l2_regularization=1.0, early_stopping=False, random_state=0).fit(np.nan_to_num(X), y)
    return lambda Z: m.predict_proba(np.nan_to_num(Z))[:, 1]


def fold_anchors(fold):
    dd = [x for x in glob.glob(str(CELLS / f"*control__f{fold}__s0*")) if (Path(x) / "meta.json").exists()][0]
    b = json.load(open(Path(dd) / "meta.json", encoding="utf-8"))["blocks"]
    return b["train"]["start"] + W + np.arange(b["train"]["n"]), b["test"]["start"] + W + np.arange(b["test"]["n"])


def main():
    rows = {}
    for fold in DEV:
        dd = [x for x in glob.glob(str(CELLS / f"*control__f{fold}__s0*")) if (Path(x) / "meta.json").exists()][0]
        b = json.load(open(Path(dd) / "meta.json", encoding="utf-8"))["blocks"]
        a_t = b["train"]["start"] + W + np.arange(b["train"]["n"])
        a_o = b["test"]["start"] + W + np.arange(b["test"]["n"])
        for tn, T in TARG.items():
            m_t, m_o = MASK.get(tn, np.ones(N, bool))[a_t], MASK.get(tn, np.ones(N, bool))[a_o]
            base = np.column_stack([HARX, CONTR]) if tn == "direction" else HARX
            yt, yo = T[a_t][m_t].astype(int), T[a_o][m_o]
            for model, fit in (("lr", fit_lr), ("gbm", fit_gbm)):
                r = {"base": float(roc_auc_score(yo, fit(base[a_t][m_t], yt)(base[a_o][m_o])))}
                for g, F in GROUPS.items():
                    X = np.column_stack([base, F])
                    r[g] = float(roc_auc_score(yo, fit(X[a_t][m_t], yt)(X[a_o][m_o])))
                rows.setdefault(model, {}).setdefault(tn, {})[fold] = r
                print(fold, tn, model, {k: round(v, 4) for k, v in r.items()}, flush=True)

    res, pv = {}, []
    for model, per_t in rows.items():
        for tn, per in per_t.items():
            res.setdefault(model, {})[tn] = {"base_mean": float(np.mean([per[f]["base"] for f in DEV]))}
            for g in GROUPS:
                dlt = np.array([per[f][g] - per[f]["base"] for f in DEV])
                m, sd, n = dlt.mean(), dlt.std(ddof=1), len(dlt)
                half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
                t = m / (sd / math.sqrt(n)) if sd > 0 else float("inf")
                p = float(2 * stats.t.sf(abs(t), n - 1))
                res[model][tn][g] = {"mean": float(m), "lo": float(m - half), "hi": float(m + half), "p": p,
                                     "positive_folds": int((dlt > 0).sum()), "pass": bool(m >= 0.005 and m - half > 0),
                                     "best_abs": float(np.mean([per[f][g] for f in DEV]))}
                pv.append((p, model, tn, g))
    pv.sort()
    k = len(pv)
    for i, (p, model, tn, g) in enumerate(pv):
        res[model][tn][g]["p_holm"] = float(min(1.0, max((k - j) * pv[j][0] for j in range(i + 1))))
    json.dump({"per_fold": rows, "paired": res, "tries": k}, open(HERE / "summary_cpu.json", "w", encoding="utf-8"), indent=1)
    lines = [f"funnel_night_v1 stage 1 (CPU), h = {S}, 9 dev folds, {k} comparisons (Holm over all)"]
    for model in rows:
        for tn in TARG:
            lines.append(f"\n[{model}] {tn}: base {res[model][tn]['base_mean']:.4f}")
            for g in GROUPS:
                v = res[model][tn][g]
                lines.append(f"  +{g:9s} {v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] -> {v['best_abs']:.4f} "
                             f"folds>0 {v['positive_folds']}/9 p {v['p']:.3f} Holm {v['p_holm']:.3f} {'PASS' if v['pass'] else '-'}")
    txt = "\n".join(lines)
    (HERE / "result_cpu.txt").write_text(txt, encoding="utf-8")
    print(txt)



if __name__ == "__main__":
    main()
