"""NT-311 on stored predictions (lead, 2026-12-02; CPU, exploratory, no verdict).

NT-311 asks whether the momentum prior (``LAMBDA_EXTENDED_TREND`` 0.1, which pulls each price head toward
the past delta over the same h bars) moves the price heads. The attribution screen has the clean contrast:
``hygiene`` (prior off) against ``hyg_noLET`` (the same bundle with the prior at its default 0.1), set A,
folds -10..-2, seed 0. The two arms differ only in the prior (``skipfix`` keeps it, so control against
skipfix is no contrast of it). ``control`` is shown for reference.

Per cell and horizon, from ``predictions_oos.npz``:
- ``auc``: the AUC of ``delta_raw`` for the sign of the realised move ``y`` on bars with |y| >= 5 bps of
  ``last_close`` (the direction metric's mask);
- ``mom``: the Spearman correlation of ``delta_raw`` with the past move over the same h bars
  (``last_close[t] - last_close[t - h]``), which the prior pulls toward.
Paired differences hygiene - hyg_noLET over the 9 folds, 95% t intervals.

Usage: python let_delta_raw.py <checkout root>   (writes let_delta_raw.txt and .json next to this file)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(sys.argv[1])
HERE = Path(__file__).parent
FOLDS = list(range(-10, -1))
cells2 = json.loads((HERE / "cells_stage2.json").read_text(encoding="utf-8"))
cellsA = json.loads((HERE / "cells_attrib.json").read_text(encoding="utf-8"))


def run_dir(arm, fold):
    key = f"{arm}|{fold}|0"
    cell = cellsA.get(key) or cells2.get(key)
    store = "funnel_night_v1_attrib" if arm.startswith("hyg_") else "funnel_night_v1_screen"
    return ROOT / "runs" / "scenarios" / store / cell["run"]


def auc(score, label):
    r = stats.rankdata(score)
    n1 = label.sum()
    n0 = len(label) - n1
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def measures(arm, fold):
    z = np.load(run_dir(arm, fold) / "predictions_oos.npz", allow_pickle=False)
    y, close, steps = z["y"], z["last_close"], z["horizon_steps"]
    out = {}
    for i, h in enumerate(steps):
        d = z[f"delta_raw__h{i}"]
        keep = np.abs(y[:, i]) >= 5e-4 * close
        out[f"auc_h{i}"] = auc(d[keep], y[keep, i] > 0)
        past = np.full_like(close, np.nan)
        past[h:] = close[h:] - close[:-h]
        ok = ~np.isnan(past)
        out[f"mom_h{i}"] = stats.spearmanr(d[ok], past[ok]).correlation
    out["auc"] = np.mean([out[f"auc_h{i}"] for i in range(len(steps))])
    out["mom"] = np.mean([out[f"mom_h{i}"] for i in range(len(steps))])
    return out


def t_ci(x):
    x = np.asarray(x, float)
    m, s, n = x.mean(), x.std(ddof=1), len(x)
    h = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
    p = 2 * stats.t.sf(abs(m / (s / np.sqrt(n))), n - 1) if s > 0 else float("nan")
    return m, m - h, m + h, p, int((x > 0).sum())


def main():
    rows = {arm: [measures(arm, f) for f in FOLDS] for arm in ("control", "hygiene", "hyg_noLET")}
    lines = ["# NT-311 on stored predictions: delta_raw with the momentum prior off (hygiene) and on (hyg_noLET)",
             "# set A folds -10..-2, seed 0; auc = delta_raw direction AUC (5 bps mask); mom = Spearman of delta_raw",
             "# with the past move over the same h bars", ""]
    summary = {}
    for key in ("auc", "auc_h0", "auc_h1", "auc_h2", "mom", "mom_h0", "mom_h1", "mom_h2"):
        means = "  ".join(f"{arm} {np.mean([r[key] for r in rows[arm]]):+.4f}" for arm in rows)
        m, lo, hi, p, pos = t_ci([a[key] - b[key] for a, b in zip(rows["hygiene"], rows["hyg_noLET"])])
        lines.append(f"{key:7} means: {means}")
        lines.append(f"{'':7} hygiene - hyg_noLET: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] p {p:.3f}, folds > 0: {pos}/9")
        summary[key] = {"means": {arm: float(np.mean([r[key] for r in rows[arm]])) for arm in rows},
                        "diff": {"mean": float(m), "lo": float(lo), "hi": float(hi), "p": float(p), "pos": pos, "n": 9}}
    (HERE / "let_delta_raw.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    lines += ["", "per fold (hygiene, hyg_noLET) auc / mom:"]
    for f, a, b in zip(FOLDS, rows["hygiene"], rows["hyg_noLET"]):
        lines.append(f"  f{f:>3}  auc {a['auc']:.4f} {b['auc']:.4f}   mom {a['mom']:+.4f} {b['mom']:+.4f}")
    (HERE / "let_delta_raw.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
