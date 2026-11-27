"""Unsigned-target predictability on Binance BTC/USDT, part B blocks (CPU only, read-only on the repo).

Targets per horizon h in (10, 15, 20) bars, anchor t (close[t] = entry):
  end_k1, end_k2  : |close[t+h]/close[t]-1| > k * sigma_t * sqrt(h)
  path_k1, path_k2: max_{j=1..h} max(high[t+j]/close[t]-1, 1-low[t+j]/close[t]) > k * sigma_t * sqrt(h)
  big20           : |close[t+h]/close[t]-1| > 20 bps
sigma_t = sqrt(mean of squared 1-min log returns over the 60 returns ending at t) (causal).
Predictors (fit on each cell's training block only, scored on its OOS block):
  har_lr   : logistic regression on log RV(15/60/240/1440) + UTC hour sin/cos + weekend
  net_var  : the network's predicted variance (predictions_oos.npz), rank as score
  net_rel  : net variance / (sigma_t^2 * h * close^2) (scale-free version for the sigma-normalised barriers)
  rv60     : trailing 60-bar realised vol alone (fitting-free)
  stack    : logistic on cal block of [har_lr logit, log net_var] -> OOS (does the head add info beyond HAR?)
Direction reference: the scorer's direction label and 5 bps mask (metrics/direction_labels.py) for the network
(must equal result.json) and the contrarian -r15 score with its sign fixed on the training block.
"""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import neural_trade  # noqa: F401
from neural_trade.experiments.scorer import load_block
from neural_trade.metrics.direction_labels import direction_labels_np

OUT = Path("D:/Разобрать/nt/acc_scratch/cpu-unsigned")
MAIN = Path("D:/Разобрать/nt/neural_trade")
CSV = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
FOLDS = [-10, -9, -8, -7, -6, -5, -4, -3, -2, -1]
DEV = FOLDS[:-1]
HN = ["h0", "h1", "h2"]
W = 59
DB = 5.0

df = pd.read_csv(CSV)
C = df["close"].to_numpy(float)
HI = df["high"].to_numpy(float)
LO = df["low"].to_numpy(float)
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
SIG = np.sqrt(RV[60])  # per-minute vol, last 60 returns ending at t
hour = TS.dt.hour.to_numpy() + TS.dt.minute.to_numpy() / 60.0
HARX = np.column_stack([np.log(RV[k] + 1e-14) for k in (15, 60, 240, 1440)]
                       + [np.sin(2 * np.pi * TS.dt.hour.to_numpy() / 24), np.cos(2 * np.pi * TS.dt.hour.to_numpy() / 24),
                          (TS.dt.dayofweek.to_numpy() >= 5).astype(float)])
ret15 = lc - np.concatenate([np.full(15, np.nan), lc[:-15]])


def fwd_max(x, h):  # max of x[t+1..t+h]
    s = pd.Series(x).rolling(h).max().to_numpy()
    out = np.full(len(x), np.nan)
    out[:-h] = s[h:]
    return out


def fwd_min(x, h):
    s = pd.Series(x).rolling(h).min().to_numpy()
    out = np.full(len(x), np.nan)
    out[:-h] = s[h:]
    return out


STEPS = [10, 15, 20]
TARG = {}
for s in STEPS:
    rend = np.full(N, np.nan)
    rend[:-s] = C[s:] / C[:-s] - 1.0
    exc = np.maximum(fwd_max(HI, s) / C - 1.0, 1.0 - fwd_min(LO, s) / C)
    thr1 = SIG * math.sqrt(s)
    TARG[s] = {"end_k1": np.abs(rend) > 1 * thr1, "end_k2": np.abs(rend) > 2 * thr1,
               "path_k1": exc > 1 * thr1, "path_k2": exc > 2 * thr1, "big20": np.abs(rend) > 20e-4,
               "_rend": rend}
TNAMES = ["end_k1", "end_k2", "path_k1", "path_k2", "big20"]


def auc(t, p):
    t = np.asarray(t, bool)
    return float(roc_auc_score(t, p)) if 0 < t.sum() < len(t) else float("nan")


def tci(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(x)
    m, sd = x.mean(), x.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    tstat = m / (sd / math.sqrt(n)) if sd > 0 else float("inf")
    return {"mean": float(m), "lo": float(m - half), "hi": float(m + half), "sd": float(sd), "t": float(tstat), "n": n}


def cell_dir(fold):
    d = [x for x in glob.glob(str(MAIN / "runs/scenarios/acc_recheck_binance" / f"*control__f{fold}__s0*"))
         if (Path(x) / "result.json").exists()]
    return Path(d[0])


def fit_lr(X, y):
    ok = np.all(np.isfinite(X), 1)
    sc = StandardScaler().fit(X[ok])
    lr = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[ok]), y[ok])
    return lambda Z: lr.decision_function(sc.transform(np.nan_to_num(Z)))


def analyse(fold):
    d = cell_dir(fold)
    meta = json.load(open(d / "meta.json", encoding="utf-8"))
    res = json.load(open(d / "result.json", encoding="utf-8"))
    S = res["scores"]
    b = meta["blocks"]
    f, _, xo = load_block(d / "predictions_oos.npz")
    fc, _, xc = load_block(d / "predictions_cal.npz")
    a_o = np.asarray(xo["anchor_bar"], int)
    a_c = np.asarray(xc["anchor_bar"], int)
    a_t = b["train"]["start"] + W + np.arange(b["train"]["n"])
    steps = [int(x) for x in f.horizon_steps]
    assert steps == STEPS, steps
    chk = {"oos_anchor_eq_meta": bool(a_o[0] == b["test"]["start"] + W and len(a_o) == b["test"]["n"]),
           "cal_anchor_eq_meta": bool(a_c[0] == b["cal"]["start"] + W and len(a_c) == b["cal"]["n"]),
           "train_ts": [str(TS[a_t[0]]), str(TS[a_t[-1]])], "meta_train": [b["train"]["first_timestamp"], b["train"]["last_timestamp"]],
           "oos_ts": [str(TS[a_o[0]]), str(TS[a_o[-1]])], "meta_test": [b["test"]["first_timestamp"], b["test"]["last_timestamp"]],
           "y_max_abs_diff": float(max(np.max(np.abs(f.y[:, i] - (C[a_o + s] - C[a_o]))) for i, s in enumerate(steps))),
           "last_close_diff": float(np.max(np.abs(f.last_close - C[a_o])))}
    # train-block targets must not reach past the train block's last anchor + h (they reach into the gap: purged by 80 bars)
    lab_o = direction_labels_np(f.y, f.last_close, DB)
    out = {"run_id": res["run_id"], "fold": fold, "check": chk, "n_oos": len(a_o), "h": {}}
    for i, (h, s) in enumerate(zip(HN, steps)):
        lab, m = lab_o[h]
        r = {"n_eff": len(a_o) // s}
        # direction check (scorer label, 5 bps mask)
        r["dir_auc_net"] = auc(lab[m] > 0.5, np.asarray(f.prob(h), float)[m])
        r["dir_auc_stored"] = S[f"{h}/direction/auc"]
        # contrarian, sign fixed on train
        lt, mt = direction_labels_np((C[a_t + s] - C[a_t])[:, None], C[a_t], DB)["h0"]
        sg = 1.0 if auc(lt[mt] > 0.5, -ret15[a_t][mt]) >= 0.5 else -1.0
        r["dir_auc_contrarian"] = auc(lab[m] > 0.5, sg * -ret15[a_o][m])
        sig_net = np.asarray(f.sigma(h), float)
        var_net = sig_net ** 2
        rel_net = var_net / (SIG[a_o] ** 2 * s * C[a_o] ** 2 + 1e-30)
        sig_net_c = np.asarray(fc.sigma(h), float)
        for tn in TNAMES:
            T = TARG[s][tn]
            yt, yo, yc = T[a_t], T[a_o], T[a_c]
            assert np.isfinite(TARG[s]["_rend"][a_o]).all()
            pred_lr = fit_lr(HARX[a_t], yt.astype(int))
            z_o, z_c = pred_lr(HARX[a_o]), pred_lr(HARX[a_c])
            q = {"rate_train": float(yt.mean()), "rate_oos": float(yo.mean()),
                 "har_lr": auc(yo, z_o), "net_var": auc(yo, var_net), "net_rel": auc(yo, rel_net),
                 "rv60": auc(yo, SIG[a_o])}
            # stack on cal: [har logit, log net var] -> OOS
            Xc = np.column_stack([z_c, np.log(sig_net_c ** 2 + 1e-30)])
            Xo = np.column_stack([z_o, np.log(var_net + 1e-30)])
            st = fit_lr(Xc, yc.astype(int))
            q["stack"] = auc(yo, st(Xo))
            # HAR refit on cal alone (same block the stack uses), so stack - har_cal isolates the head
            q["har_lr_cal"] = auc(yo, fit_lr(HARX[a_c], yc.astype(int))(HARX[a_o]))
            r[tn] = q
        out["h"][h] = r
    return out


def main():
    cells = {}
    for fo in FOLDS:
        cells[fo] = analyse(fo)
        c = cells[fo]
        print(fo, c["check"]["oos_anchor_eq_meta"], c["check"]["y_max_abs_diff"],
              [round(c["h"][h]["dir_auc_net"] - c["h"][h]["dir_auc_stored"], 12) for h in HN],
              {h: round(c["h"][h]["path_k1"]["har_lr"], 3) for h in HN}, flush=True)
    summ = {"cells": cells}
    agg = {}
    PREDS = ["har_lr", "net_var", "net_rel", "rv60", "stack", "har_lr_cal"]
    for h in HN:
        agg[f"{h}/dir_auc_net"] = tci([cells[fo]["h"][h]["dir_auc_net"] for fo in DEV])
        agg[f"{h}/dir_auc_contrarian"] = tci([cells[fo]["h"][h]["dir_auc_contrarian"] for fo in DEV])
        agg[f"{h}/n_eff_mean"] = float(np.mean([cells[fo]["h"][h]["n_eff"] for fo in DEV]))
        for tn in TNAMES:
            for p in PREDS + ["rate_oos", "rate_train"]:
                agg[f"{h}/{tn}/{p}"] = tci([cells[fo]["h"][h][tn][p] for fo in DEV])
            for a_, b_ in (("net_var", "har_lr"), ("net_rel", "har_lr"), ("rv60", "har_lr"), ("stack", "har_lr_cal"),
                           ("net_var", "rv60")):
                agg[f"{h}/{tn}/{a_} minus {b_}"] = tci([cells[fo]["h"][h][tn][a_] - cells[fo]["h"][h][tn][b_] for fo in DEV])
            agg[f"{h}/{tn}/har_lr minus dir_contrarian"] = tci(
                [cells[fo]["h"][h][tn]["har_lr"] - cells[fo]["h"][h]["dir_auc_contrarian"] for fo in DEV])
    summ["dev"] = agg
    summ["max_abs_dir_auc_diff_vs_result_json"] = float(max(abs(c["h"][h]["dir_auc_net"] - c["h"][h]["dir_auc_stored"])
                                                            for c in cells.values() for h in HN))
    json.dump(summ, open(OUT / "summary_unsigned.json", "w", encoding="utf-8"), indent=1, default=str)
    L = [f"max |dir AUC recomputed - result.json| = {summ['max_abs_dir_auc_diff_vs_result_json']:.2e}"]
    for h in HN:
        L.append(f"\n== {h} (n_eff per fold ~{agg[f'{h}/n_eff_mean']:.0f}) dir net {agg[f'{h}/dir_auc_net']['mean']:.4f}"
                 f" [{agg[f'{h}/dir_auc_net']['lo']:.4f},{agg[f'{h}/dir_auc_net']['hi']:.4f}] contrarian "
                 f"{agg[f'{h}/dir_auc_contrarian']['mean']:.4f} [{agg[f'{h}/dir_auc_contrarian']['lo']:.4f},{agg[f'{h}/dir_auc_contrarian']['hi']:.4f}]")
        for tn in TNAMES:
            row = [f"  {tn:8s} rate {agg[f'{h}/{tn}/rate_oos']['mean']:.3f}"]
            for p in PREDS:
                v = agg[f"{h}/{tn}/{p}"]
                row.append(f"{p} {v['mean']:.4f} [{v['lo']:.4f},{v['hi']:.4f}]")
            L.append(" | ".join(row))
            for k in ("net_var minus har_lr", "net_rel minus har_lr", "rv60 minus har_lr", "stack minus har_lr_cal",
                      "net_var minus rv60", "har_lr minus dir_contrarian"):
                v = agg[f"{h}/{tn}/{k}"]
                L.append(f"      {k:28s} {v['mean']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] t {v['t']:+.1f}")
    L.append("\n== fold -1 (test, shown only)")
    c = cells[-1]
    for h in HN:
        L.append(f"  {h} dir net {c['h'][h]['dir_auc_net']:.4f} contrarian {c['h'][h]['dir_auc_contrarian']:.4f} | " + " | ".join(
            f"{tn}: har {c['h'][h][tn]['har_lr']:.3f} net {c['h'][h][tn]['net_var']:.3f} rel {c['h'][h][tn]['net_rel']:.3f}"
            for tn in TNAMES))
    txt = "\n".join(L)
    (OUT / "report_unsigned.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    sys.exit(main())
