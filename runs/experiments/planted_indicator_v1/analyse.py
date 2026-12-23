"""planted_indicator_v1: read the finished cells against the references on the same bars, and apply the SPEC's rules.

Run: python analyse.py [arm ...]     (default: every arm found). CPU, seconds. Writes results.json and prints a table.
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STORE = HERE.parents[1] / "scenarios" / "planted_indicator_v1"
DEADBAND, BLOCK, DRAWS = 5e-4, 240, 1000
REFS = ("oracle", "linear", "products", "boosting")


def fast_auc(y, s):
    """AUC of s for y in {0, 1} by ranks (ties averaged)."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return (r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def load():
    cells = {}
    for d in sorted(glob.glob(str(STORE / "*"))):
        res = Path(d) / "result.json"
        if not res.exists():
            continue
        r = json.load(open(res, encoding="utf-8"))
        m = re.match(r"(.+)_(X20|X35|R10|N0)__f(-\d+)__s(\d+)$", r["cell_key"])
        if r["status"] != "done" or not m:
            continue
        cells[(m.group(1), m.group(2), int(m.group(3)))] = Path(d)
    return cells


def cell_scores(d, market, fold):
    ref = np.load(HERE / "ref_scores" / f"{market}_f{fold}.npz")
    with np.load(d / "predictions_oos.npz") as z:
        assert np.array_equal(z["extra__anchor_bar"], ref["anchor"]), "the cell's OOS bars are not the references'"
        out = {f"net__h{h}": z[f"direction_prob__h{h}"].astype(float) for h in range(3)}
        y = z["y"] / z["last_close"][:, None]
    for h in range(3):
        out[f"y__h{h}"] = y[:, h]
        for k in REFS:
            out[f"{k}__h{h}"] = ref[f"{k}__h{h}"].astype(float)
    return out


def mean_auc(sc, key, idx=None):
    v = []
    for h in range(3):
        y, s = sc[f"y__h{h}"], sc[f"{key}__h{h}"]
        if idx is not None:
            y, s = y[idx], s[idx]
        m = np.abs(y) > DEADBAND
        v.append(fast_auc(y[m] > 0, s[m]))
    return float(np.nanmean(v))


def epochs(d):
    f = d / "training_log.csv"
    if not f.exists():
        return {}
    t = pd.read_csv(f)
    st = json.load(open(d / "status.json", encoding="utf-8"))
    out = dict(epochs_run=len(t), weights_epoch=st.get("weights_epoch"), sec_per_step=st.get("sec_per_step"))
    for name, stem in (("val_dir_loss", "val_dir_loss_h"), ("val_bal_acc", "val_dir_bal_acc_h")):       # the log has no AUC (amendment 1)
        cols = [c for c in t.columns if c.startswith(stem)]
        if cols:
            out[name] = [round(float(x), 5) for x in t[cols].mean(axis=1)]
    return out


def main(arms):
    cells = load()
    arms = arms or sorted({k[0] for k in cells})
    out, rng = {}, np.random.default_rng(0)
    for arm in arms:
        for mk in ("X20", "X35", "R10", "N0"):
            folds = sorted(f for (a, m, f) in cells if a == arm and m == mk)
            if not folds:
                continue
            sc = {f: cell_scores(cells[(arm, mk, f)], mk, f) for f in folds}
            per = {f: {k: mean_auc(sc[f], k) for k in ("net",) + REFS} for f in folds}
            m = {k: float(np.mean([per[f][k] for f in folds])) for k in ("net",) + REFS}
            draws = []
            n = len(sc[folds[0]]["y__h0"])
            nb = n // BLOCK
            for _ in range(DRAWS):
                acc = []
                for f in rng.choice(folds, len(folds)):
                    idx = (rng.integers(0, nb, nb)[:, None] * BLOCK + np.arange(BLOCK)).ravel()
                    acc.append([mean_auc(sc[f], k, idx) for k in ("net", "linear", "oracle")])
                draws.append(np.mean(acc, axis=0))
            dr = np.array(draws)
            diff = dr[:, 0] - dr[:, 1]
            ret = (m["net"] - .5) / (m["oracle"] - .5)
            rb = (dr[:, 0] - .5) / (dr[:, 2] - .5)
            row = dict(folds=folds, auc=m, per_fold=per, retention=ret,
                       retention_ci=[float(np.percentile(rb, q)) for q in (2.5, 97.5)],
                       net_minus_linear=m["net"] - m["linear"],
                       net_minus_linear_ci=[float(np.percentile(diff, q)) for q in (2.5, 97.5)],
                       net_ci=[float(np.percentile(dr[:, 0], q)) for q in (2.5, 97.5)],
                       cells={str(f): dict(dir=cells[(arm, mk, f)].name, **epochs(cells[(arm, mk, f)])) for f in folds})
            above = row["net_minus_linear_ci"][0] > 0
            if mk in ("X20", "X35"):
                row["verdict"] = "finds the combination" if ret >= .7 and above else ("partly" if above else "does not find it")
            elif mk == "R10":
                row["verdict"] = "keeps a plain indicator" if ret >= .7 else "loses a plain indicator"
            else:
                row["verdict"] = "invents nothing" if abs(m["net"] - .5) <= .02 else "invents a signal"
            out.setdefault(arm, {})[mk] = row
            print(f"{arm:14s} {mk:4s} folds {folds} | net {m['net']:.4f} [{row['net_ci'][0]:.4f}, {row['net_ci'][1]:.4f}] "
                  f"oracle {m['oracle']:.4f} linear {m['linear']:.4f} boosting {m['boosting']:.4f} | R {ret:+.2f} "
                  f"[{row['retention_ci'][0]:+.2f}, {row['retention_ci'][1]:+.2f}] | net-linear {row['net_minus_linear']:+.4f} "
                  f"[{row['net_minus_linear_ci'][0]:+.4f}, {row['net_minus_linear_ci'][1]:+.4f}] -> {row['verdict']}")
            for f in folds:
                e = row["cells"][str(f)]
                print(f"      f{f}: net {per[f]['net']:.4f} oracle {per[f]['oracle']:.4f} linear {per[f]['linear']:.4f} | "
                      f"served epoch {e.get('weights_epoch')} of {e.get('epochs_run')}, val direction loss {e.get('val_dir_loss')}")
    json.dump(out, open(HERE / "results.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
