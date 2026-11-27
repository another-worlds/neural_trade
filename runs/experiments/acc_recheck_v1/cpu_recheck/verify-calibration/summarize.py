"""Summaries of results.json: per cell table, per arm x horizon fold means with paired t over folds,
and a within-fold block bootstrap (block = horizon bars) of the Brier differences."""
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(HERE, "results.json")))
H = {"h0": 10, "h1": 15, "h2": 20}

print("per cell (OOS, masked):")
cols = ["brier_result_json", "brier_stored_cal", "brier_raw", "brier_T_gd", "brier_T_bounded", "brier_platt",
        "brier_shift", "brier_const_calrate", "brier_half", "T_implied", "T_gd_refit", "T_bounded", "platt_a", "platt_b",
        "cal_mean_raw_p_masked", "cal_up_rate_masked", "oos_mean_raw_p", "oos_up_rate", "oos_mean_cal_p"]
print("arm fold h " + " ".join(c.replace("brier_", "B_") for c in cols))
for r in rows:
    print(r["arm"][:6], r["fold"], r["h"], " ".join(f"{r[c]:.4f}" for c in cols))

print()
print("fold means per arm x horizon, paired t over 5 folds (mean diff, 95% CI):")
for arm in ["control", "gru_small", "linear_indicators"]:
    for h in ["h0", "h1", "h2"]:
        rr = sorted([r for r in rows if r["arm"] == arm and r["h"] == h], key=lambda r: r["fold"])
        st = np.array([r["brier_stored_cal"] for r in rr])
        pl = np.array([r["brier_platt"] for r in rr])
        tb = np.array([r["brier_T_bounded"] for r in rr])
        cr = np.array([r["brier_const_calrate"] for r in rr])
        hf = np.array([r["brier_half"] for r in rr])

        def ci(d):
            m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            t = stats.t.ppf(0.975, len(d) - 1)
            return f"{m:+.4f} [{m - t * se:+.4f},{m + t * se:+.4f}]"
        print(f"{arm:18s} {h} stored {st.mean():.4f} (min {st.min():.4f}) T_bnd {tb.mean():.4f} platt {pl.mean():.4f} "
              f"(range {pl.min():.4f}-{pl.max():.4f}) calrate {cr.mean():.4f} half {hf.mean():.4f} | "
              f"stored-0.25 {ci(st - 0.25)} | platt-stored {ci(pl - st)} | platt-calrate {ci(pl - cr)} | "
              f"platt-half {ci(pl - hf)} | Tbnd-stored {ci(tb - st)}")

print()
print("cells with stored calibrated Brier <= 0.25:",
      [(r["arm"], r["fold"], r["h"], round(r["brier_stored_cal"], 4)) for r in rows if r["brier_stored_cal"] <= 0.25])
print("max |stored - result.json|:", max(abs(r["brier_stored_cal"] - r["brier_result_json"]) for r in rows))

# within-fold block bootstrap for control fold -93
rng = np.random.default_rng(0)
print()
print("within-fold moving-block bootstrap (block = horizon bars, 2000 reps), control:")
for fold in [96, 95, 94, 93, 92]:
    for h in ["h0", "h1"]:
        d = np.load(os.path.join(HERE, f"loss_control_{fold}_{h}.npz"))
        n, L = len(d["stored"]), H[h]
        nb = n // L
        out = {}
        for name, a, b in (("platt-stored", d["platt"], d["stored"]), ("platt-calrate", d["platt"], d["calrate"]),
                           ("stored-0.25", d["stored"], np.full(n, 0.25))):
            x = a - b
            reps = []
            for _ in range(2000):
                st = rng.integers(0, n - L, nb)
                idx = (st[:, None] + np.arange(L)[None, :]).reshape(-1)
                reps.append(x[idx].mean())
            lo, hi = np.percentile(reps, [2.5, 97.5])
            out[name] = f"{x.mean():+.4f} [{lo:+.4f},{hi:+.4f}]"
        print(fold, h, f"n={n} n_eff={n // L}", out)

print()
print("platt - T_bounded (paired t over 5 folds):")
for arm in ["control", "gru_small", "linear_indicators"]:
    for h in ["h0", "h1", "h2"]:
        rr = [r for r in rows if r["arm"] == arm and r["h"] == h]
        d = np.array([r["brier_platt"] - r["brier_T_bounded"] for r in rr])
        m, se = d.mean(), d.std(ddof=1) / np.sqrt(5)
        print(arm, h, f"{m:+.4f} [{m - 2.776 * se:+.4f},{m + 2.776 * se:+.4f}]")
print("pooled 45 cells: stored mean", np.mean([r["brier_stored_cal"] for r in rows]),
      "T_bounded mean", np.mean([r["brier_T_bounded"] for r in rows]),
      "platt mean", np.mean([r["brier_platt"] for r in rows]))
