"""Per scenario x configuration summary of cells.csv: mean AUC per horizon, paired (model - logreg_lags)
over cells with a paired t interval over cells (cells = folds, or folds x seeds), Brier minus class-prior
Brier, CRPSS, coverage, Sharpe. Also OOS date span and the splice flag (OOS after 2024-09-13).
Output: summary.txt, summary.csv
"""
import csv
import math
import os
from collections import defaultdict

from scipy import stats

OUT = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(OUT, "cells.csv"), encoding="utf-8")))


def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def mean_ci(vals):
    vals = [v for v in vals if v is not None]
    n = len(vals)
    if n == 0:
        return None, None, 0
    m = sum(vals) / n
    if n < 2:
        return m, None, n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return m, half, n


groups = defaultdict(list)
for r in rows:
    if r["status"] != "done":
        continue
    groups[(r["store"], r["scenario"], r["configuration"])].append(r)

lines = []
out_rows = []
for key in sorted(groups):
    g = groups[key]
    folds = sorted({int(r["fold"]) for r in g if r["fold"] not in ("", None)})
    seeds = sorted({r["seed"] for r in g})
    oos_first = min(r["oos_first"] for r in g if r["oos_first"])
    oos_last = max(r["oos_last"] for r in g if r["oos_last"])
    ds = sorted({r["dataset"] for r in g})
    hz = sorted({r["horizons"] for r in g})
    rec = {
        "store": key[0], "scenario": key[1], "configuration": key[2], "n_cells": len(g),
        "folds": " ".join(str(x) for x in folds), "seeds": " ".join(seeds), "dataset": "|".join(ds),
        "horizons": "|".join(hz), "oos_first": oos_first, "oos_last": oos_last,
        "after_splice": oos_last >= "2024-09-13", "train_n": "|".join(sorted({r["train_n"] for r in g})),
    }
    for h in ["h0", "h1", "h2"]:
        auc = [f(r[f"{h}_auc"]) for r in g]
        lr = [f(r[f"{h}_logreg_auc"]) for r in g]
        diff = [a - b for a, b in zip(auc, lr) if a is not None and b is not None]
        se = [f(r[f"{h}_auc_se"]) for r in g]
        m, hw, n = mean_ci(auc)
        rec[f"{h}_auc"] = m
        rec[f"{h}_auc_ci"] = hw
        rec[f"{h}_auc_cell_se"] = (sum(s for s in se if s) / max(1, len([s for s in se if s]))) if any(se) else None
        lm, lhw, _ = mean_ci(lr)
        rec[f"{h}_logreg"] = lm
        rec[f"{h}_logreg_ci"] = lhw
        dm, dhw, dn = mean_ci(diff)
        rec[f"{h}_minus_logreg"] = dm
        rec[f"{h}_minus_logreg_ci"] = dhw
        b = [f(r[f"{h}_brier"]) for r in g]
        pb = [f(r[f"{h}_prior_brier"]) for r in g]
        bd = [x - y for x, y in zip(b, pb) if x is not None and y is not None]
        bm, bhw, _ = mean_ci(bd)
        rec[f"{h}_brier"] = mean_ci(b)[0]
        rec[f"{h}_brier_minus_prior"] = bm
        rec[f"{h}_brier_minus_prior_ci"] = bhw
        rec[f"{h}_crpss"], rec[f"{h}_crpss_ci"], _ = mean_ci([f(r[f"{h}_crpss"]) for r in g])
        rec[f"{h}_cov90"] = mean_ci([f(r[f"{h}_cov90"]) for r in g])[0]
    rec["sharpe_net"], rec["sharpe_net_ci"], _ = mean_ci([f(r["sharpe_net"]) for r in g])
    rec["bh_sharpe"] = mean_ci([f(r["bh_sharpe"]) for r in g])[0]
    rec["rand_pct_sharpe"] = mean_ci([f(r["rand_pct_sharpe"]) for r in g])[0]
    out_rows.append(rec)

    def fm(x, hw=None, p=4):
        if x is None:
            return "n/a"
        s = f"{x:.{p}f}"
        if hw is not None:
            s += f"±{hw:.{p}f}"
        return s

    lines.append(
        f"{key[1]} [{key[0]}] {key[2]}: cells={len(g)} folds={rec['folds']} seeds={rec['seeds']} data={rec['dataset']} "
        f"H={rec['horizons']} OOS {oos_first[:10]}..{oos_last[:10]} after_splice={rec['after_splice']} train_n={rec['train_n']}"
    )
    for h in ["h0", "h1", "h2"]:
        lines.append(
            f"   {h}: AUC {fm(rec[h+'_auc'], rec[h+'_auc_ci'])} (per-cell SE~{fm(rec[h+'_auc_cell_se'],None,3)}) "
            f"logreg {fm(rec[h+'_logreg'], rec[h+'_logreg_ci'])} model-logreg {fm(rec[h+'_minus_logreg'], rec[h+'_minus_logreg_ci'])} "
            f"| Brier {fm(rec[h+'_brier'])} minus prior {fm(rec[h+'_brier_minus_prior'], rec[h+'_brier_minus_prior_ci'])} "
            f"| CRPSS {fm(rec[h+'_crpss'], rec[h+'_crpss_ci'])} cov90 {fm(rec[h+'_cov90'],None,3)}"
        )
    lines.append(
        f"   sharpe_net {fm(rec['sharpe_net'], rec['sharpe_net_ci'],3)} buy&hold {fm(rec['bh_sharpe'],None,3)} random pct {fm(rec['rand_pct_sharpe'],None,1)}"
    )

open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines))
with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
    w.writeheader()
    w.writerows(out_rows)
print("\n".join(lines))
