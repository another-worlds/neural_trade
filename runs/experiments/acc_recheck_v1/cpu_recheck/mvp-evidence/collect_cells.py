"""Collect every scenario cell (result.json + meta.json) under runs/ into one CSV ledger.

Read-only on the repo. Output: cells.csv and cells_summary.txt in this folder.
AUC noise: Hanley-McNeil-style approximation with n_eff = n_scored // horizon, balanced classes:
SE ~= sqrt((n1+n2+1)/(12*n1*n2)) with n1 = n2 = n_eff/2.
"""
import csv
import glob
import json
import math
import os
import sys

REPO = "D:/Разобрать/nt/neural_trade"
OUT = os.path.dirname(os.path.abspath(__file__))
H = {"h0": 10, "h1": 15, "h2": 20}


def auc_se(n_eff):
    if not n_eff or n_eff < 4:
        return float("nan")
    n1 = n2 = n_eff / 2.0
    return math.sqrt((n1 + n2 + 1) / (12.0 * n1 * n2))


rows = []
for res in sorted(glob.glob(f"{REPO}/runs/**/result.json", recursive=True)):
    d = os.path.dirname(res)
    meta_p = os.path.join(d, "meta.json")
    if not os.path.exists(meta_p):
        continue
    try:
        r = json.load(open(res, encoding="utf-8"))
        m = json.load(open(meta_p, encoding="utf-8"))
    except Exception as e:  # noqa
        print("skip", res, e, file=sys.stderr)
        continue
    sc = r.get("scores")
    if not sc:
        continue
    eng = m.get("engine", {})
    blocks = m.get("blocks", {})
    test = blocks.get("test", {})
    tr = blocks.get("train", {})
    ds = m.get("dataset", {})
    row = {
        "store": os.path.relpath(d, f"{REPO}/runs").replace("\\", "/").split("/")[0],
        "scenario": r.get("scenario"),
        "run_id": r.get("run_id"),
        "status": r.get("status"),
        "configuration": eng.get("configuration"),
        "fold": eng.get("fold"),
        "n_usable_folds": eng.get("n_usable_folds"),
        "role": r.get("role"),
        "seed": eng.get("seed"),
        "dataset": os.path.basename(str(ds.get("path"))),
        "horizons": ",".join(str(x) for x in m.get("setup", {}).get("HORIZON_STEPS", [])),
        "lookback": m.get("setup", {}).get("LOOKBACK"),
        "train_first": tr.get("first_timestamp"),
        "train_last": tr.get("last_timestamp"),
        "train_n": tr.get("n"),
        "oos_first": test.get("first_timestamp"),
        "oos_last": test.get("last_timestamp"),
        "oos_n": test.get("n"),
        "epochs": sc.get("train/epochs_run"),
        "served_epoch": sc.get("train/weights_epoch"),
    }
    hs = m.get("setup", {}).get("HORIZON_STEPS", [10, 15, 20])
    for i, h in enumerate(["h0", "h1", "h2"]):
        hb = hs[i] if i < len(hs) else None
        tp = sc.get(f"{h}/direction/tp")
        fp = sc.get(f"{h}/direction/fp")
        tn = sc.get(f"{h}/direction/tn")
        fn = sc.get(f"{h}/direction/fn")
        n_sc = None
        if None not in (tp, fp, tn, fn):
            n_sc = tp + fp + tn + fn
        n_eff = int(n_sc // hb) if (n_sc and hb) else None
        row[f"{h}_auc"] = sc.get(f"{h}/direction/auc")
        row[f"{h}_auc_se"] = auc_se(n_eff) if n_eff else None
        row[f"{h}_n_eff"] = n_eff
        row[f"{h}_logreg_auc"] = sc.get(f"baseline/logreg_lags/{h}/direction/auc")
        row[f"{h}_brier"] = sc.get(f"{h}/direction/brier")
        row[f"{h}_prior_brier"] = sc.get(f"baseline/class_prior/{h}/direction/brier")
        row[f"{h}_logreg_brier"] = sc.get(f"baseline/logreg_lags/{h}/direction/brier")
        row[f"{h}_crpss"] = sc.get(f"{h}/variance/crpss")
        row[f"{h}_cov90"] = sc.get(f"{h}/variance/coverage90")
        row[f"{h}_mcc"] = sc.get(f"{h}/direction/mcc")
        row[f"{h}_delta_corr"] = sc.get(f"{h}/delta_raw/corr")
    row["sharpe_net"] = sc.get("backtest/sharpe_net")
    row["n_trades"] = sc.get("backtest/n_trades")
    row["hit_rate"] = sc.get("backtest/hit_rate")
    row["bh_sharpe"] = sc.get("backtest/buy_and_hold/sharpe_net")
    row["rand_sharpe_mean"] = sc.get("backtest/random_same_freq/random_mean_sharpe_net")
    row["rand_pct_sharpe"] = sc.get("backtest/random_same_freq/percentile_sharpe_net")
    rows.append(row)

keys = list(rows[0].keys())
with open(os.path.join(OUT, "cells.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow(r)

# random_same_freq keys discovery
some = json.load(open(glob.glob(f"{REPO}/runs/scenarios/capacity_v1/*/result.json")[0], encoding="utf-8"))
print("random keys:", [k for k in some["scores"] if "random_same_freq" in k])
print("n rows", len(rows))
