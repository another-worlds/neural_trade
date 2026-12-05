"""nt107_nt395_s2: what a stage 3 of window_sigma's h1 CRPSS could show (SPEC "What a pass leads to"), from the noise
this screen measured (CPU; reads results.json and ../nt107_nt395_s2/power_inputs.json).

Model of a fold's paired difference: d_f = effect + interaction_f + (seed noise of the arm) - (seed noise of control).
With one seed (this screen): var = s_int^2 + 2 s_seed^2. With k seeds per fold, averaged: s_int^2 + 2 s_seed^2 / k.
s_seed is the within-fold seed sd of today's network on set B (power_inputs.json, 0.0054 for h1 CRPSS; it includes the
cuDNN run-to-run part that DETERMINISTIC_GRU would remove, so this is conservative). s_int follows from this screen's
sd of the 1-seed fold differences. The stage-3 rule is the comparator's (NT-032): confirmed when the 95% interval's
lower bound is at least the minimum effect (+0.010, SPEC), over 5 folds x 3 seeds.
Writes stage3_power.json next to this file.
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
res = json.load(open(HERE / "results.json", encoding="utf-8"))
pin = json.load(open(HERE / "power_inputs.json", encoding="utf-8"))
sd1 = res["pairs"]["window_sigma"]["crpss"]["sd"]
s_seed = pin["seed_sd"]["hygiene"]["crpss"]
s_int2 = max(sd1 ** 2 - 2 * s_seed ** 2, 0.0)
out = {"sd_1seed_fold_diff": sd1, "seed_sd": s_seed, "interaction_sd": float(np.sqrt(s_int2)), "rows": []}
rng = np.random.default_rng(11)
for n_folds, k in ((5, 3), (5, 5), (7, 3)):
    sd = float(np.sqrt(s_int2 + 2 * s_seed ** 2 / k))
    t = stats.t.ppf(0.975, n_folds - 1)
    for true in (0.0102, 0.015, 0.020, 0.025):
        d = rng.normal(true, sd, size=(100_000, n_folds))
        lo = d.mean(1) - t * d.std(1, ddof=1) / np.sqrt(n_folds)
        out["rows"].append({"folds": n_folds, "seeds": k, "fold_sd": sd, "true_effect": true,
                            "p_confirm": float((lo >= 0.010).mean())})
json.dump(out, open(HERE / "stage3_power.json", "w", encoding="utf-8"), indent=1)
print(f"1-seed fold sd {sd1:.4f}, seed sd {s_seed:.4f}, interaction sd {np.sqrt(s_int2):.4f}")
for r in out["rows"]:
    print(f"  {r['folds']} folds x {r['seeds']} seeds (fold sd {r['fold_sd']:.4f}): true {r['true_effect']:+.4f} -> "
          f"P(confirm at +0.010) {r['p_confirm']:.3f}")
