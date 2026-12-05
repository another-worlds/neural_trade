"""nt107_nt395_s2: the noise and power inputs of the SPEC, computed BEFORE any GPU time (CPU only).

Reads the stored funnel_night_v1 cells (main checkout, read-only): stage 2 (set A, seed 0: control, skipfix,
hygiene), the attribution screen (set A, seed 0: hyg_noVC, hyg_noTIN, hyg_noLET) and stage 3 (set B, seeds 0-2:
control, hygiene). The funnel's `hygiene` arm is today's default network (D-073), so its numbers are the best stored
picture of this screen's `control`.

Per cell (the SPEC's definitions):
  dir    mean over h0-h2 of the scorer's stored h*/direction/auc (5 bps mask)
  size   Spearman of the predicted sigma_h1 ($) with |y_h1| (predictions_oos.npz)
  crpss  the scorer's stored h1/variance/crpss
  ldisp  ln(E[(y_h1 - delta_raw_h1)^2] / E[sigma_h1^2]) over the OOS block (acc_recheck_v1 C1's E[r^2]/E[v], in logs)
  adisp  |ldisp|
Then: the within-fold seed sd (set B), the paired-difference sd of arm pairs on set A, and the power of the
stage-2 pass rule by simulation.

Run: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONPATH=<worktree>/src python power_inputs.py
Writes power_inputs.json and power_inputs.txt next to this file.
"""
import glob
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
MAIN = Path("D:/Разобрать/nt/neural_trade")
SET_A = [-10, -9, -8, -7, -6, -5, -4, -3, -2]
SET_B = [-10, -9, -8, -7, -6]


def cell_dir(scen, arm, fold, seed):
    d = [x for x in glob.glob(str(MAIN / "runs/scenarios" / scen / f"*-{arm}__f{fold}__s{seed}-*"))
         if (Path(x) / "result.json").exists()]
    if len(d) != 1:
        raise SystemExit(f"{scen} {arm} {fold} {seed}: {len(d)} done cells")
    return Path(d[0])


def score(d):
    s = json.load(open(d / "result.json", encoding="utf-8"))["scores"]
    z = np.load(d / "predictions_oos.npz", allow_pickle=True)
    y = np.asarray(z["y"], float)[:, 1]
    scale = float(z["pred_scale"])
    sig = np.sqrt(np.maximum(np.asarray(z["variance_scaled__h1"], float), 0.0)) * scale
    r2 = (y - np.asarray(z["delta_raw__h1"], float)) ** 2
    ld = float(np.log(r2.mean() / (sig ** 2).mean()))
    return {"dir": float(np.mean([s[f"h{i}/direction/auc"] for i in range(3)])),
            "size": float(stats.spearmanr(sig, np.abs(y)).correlation),
            "crpss": float(s["h1/variance/crpss"]), "ldisp": ld, "adisp": abs(ld), "run": d.name}


METRICS = ("dir", "size", "crpss", "ldisp", "adisp")
cells = {}
for arm in ("control", "skipfix", "hygiene"):
    for f in SET_A:
        cells[f"A|{arm}|{f}|0"] = score(cell_dir("funnel_night_v1_screen", arm, f, 0))
for arm in ("hyg_noVC", "hyg_noTIN", "hyg_noLET"):
    for f in SET_A:
        cells[f"A|{arm}|{f}|0"] = score(cell_dir("funnel_night_v1_attrib", arm, f, 0))
for arm in ("control", "hygiene"):
    for f in SET_B:
        for s in (0, 1, 2):
            cells[f"B|{arm}|{f}|{s}"] = score(cell_dir("funnel_night_v1_confirm", arm, f, s))

out = {"cells": cells, "levels": {}, "seed_sd": {}, "pairs": {}, "power": {}}
L = ["# nt107_nt395_s2 power inputs (stored funnel_night_v1 cells; CPU)", ""]

# 1. Levels of today's default network (funnel `hygiene`) on set A and set B.
L.append("## Levels of the D-073 network (funnel `hygiene`)")
for tag, keys in (("set A s0", [f"A|hygiene|{f}|0" for f in SET_A]),
                  ("set B s0-2", [f"B|hygiene|{f}|{s}" for f in SET_B for s in (0, 1, 2)])):
    lv = {m: [cells[k][m] for k in keys] for m in METRICS}
    out["levels"][tag] = {m: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
                          for m, v in lv.items()}
    ratio = np.exp(lv["ldisp"])
    out["levels"][tag]["ratio_Er2_Ev"] = {"mean": float(np.mean(ratio)), "min": float(ratio.min()),
                                          "max": float(ratio.max())}
    L.append(f"  {tag}: " + "  ".join(f"{m} {np.mean(v):+.4f} [{np.min(v):+.4f}, {np.max(v):+.4f}]"
                                       for m, v in lv.items())
             + f"  E[r2]/E[v] {np.mean(ratio):.2f} [{ratio.min():.2f}, {ratio.max():.2f}]")
for tag, keys in (("set A s0 control (pre-D-073)", [f"A|control|{f}|0" for f in SET_A]),):
    ratio = np.exp([cells[k]["ldisp"] for k in keys])
    out["levels"][tag] = {"ratio_Er2_Ev": {"mean": float(np.mean(ratio)), "min": float(ratio.min()),
                                           "max": float(ratio.max())}}
    L.append(f"  {tag}: E[r2]/E[v] {np.mean(ratio):.2f} [{ratio.min():.2f}, {ratio.max():.2f}]")
L.append("")

# 2. Within-fold seed sd on set B (3 seeds x 5 folds; pooled, 10 df).
L.append("## Within-fold seed sd, set B (pooled over 5 folds, 10 df)")
for arm in ("control", "hygiene"):
    rec = {}
    for m in METRICS:
        ss, df = 0.0, 0
        for f in SET_B:
            x = np.array([cells[f"B|{arm}|{f}|{s}"][m] for s in (0, 1, 2)])
            ss += float(((x - x.mean()) ** 2).sum())
            df += 2
        rec[m] = float(np.sqrt(ss / df))
    out["seed_sd"][arm] = rec
    L.append(f"  {arm:8s} " + "  ".join(f"{m} {v:.4f}" for m, v in rec.items()))
L.append("")


# 3. Paired differences on set A (seed 0 in both arms).
def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    return float(m), float(m - t * se), float(m + t * se), float(x.std(ddof=1))


L.append("## Paired differences a - b on set A (9 folds, seed 0): mean [95% t], sd of the fold differences")
PAIRS = [("hyg_noLET", "hygiene", "near-null: one loss weight 0.1 vs 0, no metric moved (funnel attribution)"),
         ("hyg_noTIN", "hygiene", "small change: TRUNK_INPUT_NORM off"),
         ("hyg_noVC", "hygiene", "a real effect on size: VARIANCE_CONTEXT off"),
         ("skipfix", "control", "a real effect on direction (pre-D-073 base)"),
         ("hygiene", "control", "the bundle (pre-D-073 base)")]
for a, b, why in PAIRS:
    rec = {"why": why}
    for m in METRICS:
        d = [cells[f"A|{a}|{f}|0"][m] - cells[f"A|{b}|{f}|0"][m] for f in SET_A]
        mean, lo, hi, sd = tci(d)
        rec[m] = {"mean": mean, "lo": lo, "hi": hi, "sd": sd, "diffs": d}
    out["pairs"][f"{a}-{b}"] = rec
    L.append(f"  {a} - {b} ({why})")
    for m in METRICS:
        x = rec[m]
        L.append(f"     {m:6s} {x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]  sd {x['sd']:.4f}")
L.append("")

# Stage 3: the fold-mean difference hygiene - control over seeds (set B), its sd.
rec = {}
for m in METRICS:
    d = [np.mean([cells[f"B|hygiene|{f}|{s}"][m] for s in (0, 1, 2)])
         - np.mean([cells[f"B|control|{f}|{s}"][m] for s in (0, 1, 2)]) for f in SET_B]
    mean, lo, hi, sd = tci(d)
    rec[m] = {"mean": mean, "lo": lo, "hi": hi, "sd": sd}
out["pairs"]["B:hygiene-control (3-seed fold means)"] = rec
L.append("  set B hygiene - control on 3-seed fold means (5 folds): "
         + "  ".join(f"{m} {rec[m]['mean']:+.4f} sd {rec[m]['sd']:.4f}" for m in METRICS))
L.append("")


# 4. Power of the stage-2 rule by simulation (normal fold differences, sd sigma, n folds).
def sim_pass(n, delta_true, sigma, rule, thr, nsim=40000, seed=7):
    rng = np.random.default_rng(seed)
    d = rng.normal(delta_true, sigma, size=(nsim, n))
    m = d.mean(1)
    se = d.std(1, ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    lo, hi = m - t * se, m + t * se
    if rule == "superiority":          # mean >= effect and lower bound > 0
        ok = (m >= thr) & (lo > 0)
    elif rule == "non_inferiority":    # lower bound > -margin
        ok = lo > -thr
    else:
        raise ValueError(rule)
    return float(ok.mean())


L.append("## Power of the stage-2 rule (simulated, 40,000 draws; P(pass))")
DESIGN = {
    "crpss_superiority": {"rule": "superiority", "thr": 0.010, "sigmas": [0.0066, 0.0090, 0.0115, 0.0150],
                          "truths": [0.0, 0.010, 0.020, 0.030]},
    "size_superiority": {"rule": "superiority", "thr": 0.020, "sigmas": [0.0080, 0.0150, 0.0220, 0.0280],
                         "truths": [0.0, 0.020, 0.040, 0.060]},
    "crpss_noninf_m0.005": {"rule": "non_inferiority", "thr": 0.005, "sigmas": [0.0040, 0.0066, 0.0090],
                            "truths": [-0.005, 0.0, 0.005]},
    "crpss_noninf_m0.010": {"rule": "non_inferiority", "thr": 0.010, "sigmas": [0.0040, 0.0066, 0.0090],
                            "truths": [-0.010, 0.0, 0.005]},
    "dir_noninf_m0.005": {"rule": "non_inferiority", "thr": 0.005, "sigmas": [0.0035, 0.0060, 0.0090],
                          "truths": [-0.005, 0.0, 0.005]},
}
for name, dsg in DESIGN.items():
    res = {}
    L.append(f"  {name} ({dsg['rule']}, threshold {dsg['thr']})")
    for sg in dsg["sigmas"]:
        for n in (5, 6, 7, 8, 9):
            row = {f"{tr:+.3f}": sim_pass(n, tr, sg, dsg["rule"], dsg["thr"]) for tr in dsg["truths"]}
            res[f"sd{sg}_n{n}"] = row
            L.append(f"     sd {sg:.4f} n {n}: " + "  ".join(f"true {k} -> {v:.2f}" for k, v in row.items()))
    out["power"][name] = {"rule": dsg["rule"], "threshold": dsg["thr"], "p_pass": res}
L.append("")

json.dump(out, open(HERE / "power_inputs.json", "w", encoding="utf-8"), indent=1)
open(HERE / "power_inputs.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
