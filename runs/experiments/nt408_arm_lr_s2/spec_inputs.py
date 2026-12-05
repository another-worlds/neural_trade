"""nt408_arm_lr_s2: the numbers the SPEC cites, from stored light files only (CPU; no TensorFlow; nothing trained).

Run: PYTHONIOENCODING=utf-8 python spec_inputs.py   (from anywhere; reads <worktree>/runs, writes spec_inputs.json and
spec_inputs.txt next to this file)

A. Served epoch and epochs run of every stored done cell on the Binance timed layout (all at LR 1e-3).
B. The LR 1e-3 cells of control and window_sigma that this screen pairs with (nt107_nt395_s2, set A, seed 0).
C. How the training and validation objectives part at LR 1e-3 (those cells' training_log.csv).
D. The cost model: launch wall = launch overhead + cell overhead + epochs x epoch seconds, on a quiet machine
   (funnel_night_v1's cells) and under load (nt107_nt395_s2's and monitor_oos_v1's cells).
E. Planning epochs per (arm, LR), the projected GPU time per fold, and the folds that fit in 150 and 180 minutes.
F. Noise inputs: nt107_nt395_s2's paired fold differences, the within-fold seed sd (power_inputs.json), the fast path's
   run-to-run spread at served epoch 2 (nt312_determinism's stores).
G. The per-arm choice rule (SPEC "The choice rule") under planning noise, simulated.
H. A stage 3's power against its true effect (the model of nt107_nt395_s2/stage3_power.py).
"""
import csv
import glob
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
SC = WT / "runs" / "scenarios"
S2 = WT / "runs" / "experiments" / "nt107_nt395_s2"
NT312 = WT / "runs" / "experiments" / "nt312_determinism"
TIMED = ("funnel_night_v1_screen", "funnel_night_v1_confirm", "funnel_night_v1_attrib", "acc_recheck_binance",
         "monitor_oos_v1_bt_h1", "monitor_oos_v1_bt_h2", "nt107_nt395_s2")
QUIET = ("funnel_night_v1_screen", "funnel_night_v1_confirm", "funnel_night_v1_attrib")
LOADED = ("nt107_nt395_s2", "monitor_oos_v1_bt_h1", "monitor_oos_v1_bt_h2")
FOLDS = [-10, -6, -2, -8, -4, -9, -5]          # nt107_nt395_s2's complete folds, in its order
ARMS = ("control", "window_sigma")
LRS = (1e-3, 5e-4, 2.5e-4)
EPOCHS, EARLY = 14, 6
DELTA = 0.005                                  # the choice rule's minimum gain in h1 CRPSS
STAGE3_EFFECT = 0.010                          # NT-107's minimum effect (nt107_nt395_s2 SPEC)
out = {}
txt = []


def say(s=""):
    print(s)
    txt.append(s)


def cfg_val(text, key):
    for ln in text.splitlines():
        if ln.startswith(key + ":"):
            return ln.split(":", 1)[1].split("#")[0].strip()
    return ""


def cells(scenario):
    for d in sorted((SC / scenario).iterdir()):
        if not d.is_dir() or "__f" not in d.name:
            continue
        try:
            st = json.load(open(d / "status.json", encoding="utf-8"))
            meta = json.load(open(d / "meta.json", encoding="utf-8"))
            cfg = (d / "config.yaml").read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
        if not st.get("done"):
            continue
        yield d, st, meta["engine"], cfg


# ---------------------------------------------------------------- A. served epochs on the Binance timed layout
say("# nt408_arm_lr_s2 SPEC inputs (stored light files; CPU)")
say()
say("## A. Served epoch (best validation, 1-based) and epochs run, Binance timed layout, LR 1e-3, batch 1024, EARLY 6")
A = {}
for sc in TIMED:
    for d, st, eng, cfg in cells(sc):
        assert cfg_val(cfg, "FOLD_LAYOUT") == "timed" and cfg_val(cfg, "BATCH_SIZE") == "1024", d
        assert float(cfg_val(cfg, "LR")) == 1e-3 and cfg_val(cfg, "EARLY") == "6", d
        key = f"{sc}/{eng['configuration']}"
        A.setdefault(key, {"served": [], "ran": []})
        A[key]["served"].append(int(st["weights_epoch"]))
        A[key]["ran"].append(int(st["epochs_completed"]))
for key, v in A.items():
    v["n"], v["served_median"] = len(v["served"]), float(np.median(v["served"]))
    v["served"], v["ran"] = sorted(v["served"]), sorted(v["ran"])
    say(f"  {key:46s} n {v['n']:2d}  served {v['served']}  (median {v['served_median']:.0f})  ran {v['ran']}")
out["A_served_epochs"] = A

# ---------------------------------------------------------------- B. the 1e-3 cells this screen pairs with
say()
say("## B. The LR 1e-3 cells this screen pairs with (nt107_nt395_s2, seed 0)")
res = json.load(open(S2 / "results.json", encoding="utf-8"))
B = {}
for arm in ARMS:
    B[arm] = {}
    for f in FOLDS:
        c = res["cells"][arm][str(f)]
        d = SC / "nt107_nt395_s2" / c["run"]
        pm = json.load(open(d / "artifacts" / "calibration" / "pipeline_meta.json", encoding="utf-8"))
        r = json.load(open(d / "result.json", encoding="utf-8"))
        pf = json.load(open(d / "preflight.json", encoding="utf-8"))
        B[arm][str(f)] = {"run": c["run"], "served": int(c["weights_epoch"]), "ran": int(c["epochs_run"]),
                          "crpss": c["crpss"], "dir": c["dir"],
                          "sigma_dispersion_h1": r["scores"]["h1/variance/sigma_dispersion"],
                          "direction_signal": pm.get("direction_signal"),
                          "preflight_overfit_reduction": pf["census"]["maths"]["overfit"]["reduction"]}
        b = B[arm][str(f)]
        sig = "".join(v[0] for v in (b["direction_signal"] or {}).values())
        say(f"  {arm:13s} f{f:4d} served {b['served']} ran {b['ran']:2d} crpss {b['crpss']:.4f} dir {b['dir']:.4f} "
            f"sigma_disp {b['sigma_dispersion_h1']:.3f} signal {sig} overfit {b['preflight_overfit_reduction']:.3f}  "
            f"{b['run']}")
out["B_lr1e3_cells"] = B

# ---------------------------------------------------------------- C. training against validation at 1e-3
say()
say("## C. LR 1e-3: the objective from the served epoch to the stop (training_log.csv)")
C = {}
for arm in ARMS:
    rows = []
    for f in FOLDS:
        d = SC / "nt107_nt395_s2" / B[arm][str(f)]["run"]
        with open(d / "training_log.csv", encoding="utf-8") as fh:
            log = list(csv.DictReader(fh))
        s = B[arm][str(f)]["served"] - 1                       # 0-based row of the served epoch
        tr = [float(x["loss"]) for x in log]
        va = [float(x["val_loss"]) for x in log]
        rows.append({"fold": f, "train_served": tr[s], "train_stop": tr[-1], "val_served": va[s], "val_stop": va[-1],
                     "train_ratio": tr[-1] / tr[s], "val_ratio": va[-1] / va[s],
                     "train_dir_first": float(log[0]["dir_loss"]), "train_dir_stop": float(log[-1]["dir_loss"]),
                     "val_dir_first": float(log[0]["val_dir_loss"]), "val_dir_stop": float(log[-1]["val_dir_loss"])})
    C[arm] = rows
    tr_r = [r["train_ratio"] for r in rows]
    va_r = [r["val_ratio"] for r in rows]
    say(f"  {arm:13s} training objective at the stop / at the served epoch: {min(tr_r):.2f}-{max(tr_r):.2f}; "
        f"validation objective: {min(va_r):.2f}-{max(va_r):.2f}")
    say(f"  {'':13s} training direction BCE (sum of 3 horizons) epoch 1 -> stop: "
        f"{min(r['train_dir_first'] for r in rows):.3f}-{max(r['train_dir_first'] for r in rows):.3f} -> "
        f"{min(r['train_dir_stop'] for r in rows):.3f}-{max(r['train_dir_stop'] for r in rows):.3f}; validation: "
        f"{min(r['val_dir_first'] for r in rows):.3f}-{max(r['val_dir_first'] for r in rows):.3f} -> "
        f"{min(r['val_dir_stop'] for r in rows):.3f}-{max(r['val_dir_stop'] for r in rows):.3f}")
out["C_train_vs_val"] = C
steps = []
for f in FOLDS:
    d = SC / "nt107_nt395_s2" / B["control"][str(f)]["run"]
    s = [json.loads(x) for x in open(d / "steps.jsonl", encoding="utf-8")]
    e1 = [x for x in s if x["epoch"] == 1]
    steps.append(e1[0]["step"] - e1[0]["batch"])
out["steps_per_epoch"] = sorted(set(steps))
say(f"  steps per epoch (43,200 training windows at batch 1024): {sorted(set(steps))}")

# ---------------------------------------------------------------- D. the cost model
say()
say("## D. Cost model: cell wall_s = overhead + epochs x epoch seconds (+ the launch overhead per launch)")


def cost_group(names):
    oh, ep, sps = [], [], []
    for sc in names:
        for d, st, _eng, _cfg in cells(sc):
            r = json.load(open(d / "result.json", encoding="utf-8"))
            t = [json.loads(x)["time"] for x in open(d / "metrics.jsonl", encoding="utf-8")]
            e = float(np.median(np.diff(t)))
            ep.append(e)
            oh.append(r["wall_s"] - st["epochs_completed"] * e)
            sps.append(st["sec_per_step"])
    return {"n": len(ep), "epoch_s_median": float(np.median(ep)), "epoch_s_range": [min(ep), max(ep)],
            "overhead_s_median": float(np.median(oh)), "overhead_s_range": [min(oh), max(oh)],
            "sec_per_step_median": float(np.median(sps))}


D = {"quiet": cost_group(QUIET), "loaded": cost_group(LOADED)}
with open(S2 / "cells_wall.tsv", encoding="utf-8") as fh:
    drv = {r["cell_dir"]: float(r["wall_s"]) for r in csv.DictReader(fh, delimiter="\t")}
launch = [drv[k] - json.load(open(SC / "nt107_nt395_s2" / k / "result.json", encoding="utf-8"))["wall_s"] for k in drv]
D["launch_overhead_s_median"] = float(np.median(launch))
for k in ("quiet", "loaded"):
    g = D[k]
    say(f"  {k:6s} n {g['n']:2d}: epoch {g['epoch_s_median']:.1f} s [{g['epoch_s_range'][0]:.1f}, "
        f"{g['epoch_s_range'][1]:.1f}], overhead {g['overhead_s_median']:.0f} s [{g['overhead_s_range'][0]:.0f}, "
        f"{g['overhead_s_range'][1]:.0f}], sec_per_step {g['sec_per_step_median']:.3f}")
say(f"  launch overhead (driver wall - cell wall_s, nt107_nt395_s2): median {D['launch_overhead_s_median']:.1f} s")
out["D_cost"] = D

# ---------------------------------------------------------------- E. planning epochs and the projected cost
say()
say("## E. Planning: served epoch at LR 1e-3/k from the 1e-3 cells, epochs run = min(14, served + 6)")
E = {}
for label, power in (("linear", 1.0), ("sqrt", 0.5)):
    per_fold = []
    for f in FOLDS:
        tot = 0
        for arm in ARMS:
            s1 = B[arm][str(f)]["served"]
            for lr in LRS[1:]:
                k = (1e-3 / lr) ** power
                served = int(min(EPOCHS, max(1, round(s1 * k))))
                tot += min(EPOCHS, served + EARLY)
        per_fold.append(tot)
    E[label] = {"epochs_per_fold": per_fold, "mean": float(np.mean(per_fold))}
E["cap_all"] = 4 * EPOCHS
for label in ("linear", "sqrt"):
    say(f"  {label:6s} (served x k^{1.0 if label == 'linear' else 0.5}): epochs of the 4 new cells per fold "
        f"{E[label]['epochs_per_fold']}, mean {E[label]['mean']:.1f}")
say(f"  at most (every new cell runs 14 epochs): {E['cap_all']}")
proj = {}
for mk in ("quiet", "loaded"):
    g = D[mk]
    for label, ep in (("sqrt", E["sqrt"]["mean"]), ("linear", E["linear"]["mean"]), ("cap", E["cap_all"])):
        fold_s = 4 * (D["launch_overhead_s_median"] + g["overhead_s_median"]) + g["epoch_s_median"] * ep
        cum = np.cumsum([fold_s] * 7) / 60
        proj[f"{mk}/{label}"] = {"fold_min": fold_s / 60, "folds_in_150": int((cum <= 150).sum()),
                                 "folds_in_180": int((cum <= 180).sum()), "five_folds_min": float(cum[4])}
        p = proj[f"{mk}/{label}"]
        say(f"  {mk:6s} {label:6s}: {p['fold_min']:5.1f} min per fold; 5 folds {p['five_folds_min']:5.1f} min; "
            f"folds within 150 min {p['folds_in_150']}, within 180 min {p['folds_in_180']}")
say("  Alternatives (the same model): re-running the two 1e-3 cells (their stored epochs run), or adding ratio_floor at")
say("  the two lower LRs (control's planning epochs):")
alt = {}
for name in ("rerun_1e-3", "ratio_floor"):
    for label, power in (("sqrt", 0.5), ("linear", 1.0)):
        extra = []
        for f in FOLDS:
            if name == "rerun_1e-3":
                extra.append([B[a][str(f)]["ran"] for a in ARMS])
            else:
                s1 = B["control"][str(f)]["served"]
                extra.append([min(EPOCHS, int(min(EPOCHS, max(1, round(s1 * (1e-3 / lr) ** power)))) + EARLY)
                              for lr in LRS[1:]])
        n_extra = len(extra[0])
        ep_extra = float(np.mean([sum(x) for x in extra]))
        for mk in ("quiet", "loaded"):
            g = D[mk]
            base = 4 * (D["launch_overhead_s_median"] + g["overhead_s_median"]) + g["epoch_s_median"] * E[label]["mean"]
            add = n_extra * (D["launch_overhead_s_median"] + g["overhead_s_median"]) + g["epoch_s_median"] * ep_extra
            fold_s = base + add
            cum = np.cumsum([fold_s] * 7) / 60
            alt[f"{name}/{mk}/{label}"] = {"fold_min": fold_s / 60, "folds_in_150": int((cum <= 150).sum()),
                                           "five_folds_min": float(cum[4])}
            a = alt[f"{name}/{mk}/{label}"]
            say(f"  + {name:11s} {mk:6s} {label:6s}: {a['fold_min']:5.1f} min per fold; 5 folds {a['five_folds_min']:5.1f}"
                f" min; folds within 150 min {a['folds_in_150']}")
out["E_planning"] = {"epochs": E, "projection": proj, "alternatives": alt}

# ---------------------------------------------------------------- F. noise inputs
say()
say("## F. Noise inputs")
F = {}
for arm in ("window_sigma", "ratio_floor"):
    for m in ("crpss", "dir"):
        dd = [res["cells"][arm][str(f)][m] - res["cells"]["control"][str(f)][m] for f in FOLDS]
        F[f"{arm}-control/{m}"] = {"sd": float(np.std(dd, ddof=1)), "max_abs": float(np.max(np.abs(dd))), "n": len(dd)}
        say(f"  nt107_nt395_s2 {arm} - control, {m}: sd of the 7 fold differences {F[f'{arm}-control/{m}']['sd']:.4f}, "
            f"largest |difference| {F[f'{arm}-control/{m}']['max_abs']:.4f}")
pin = json.load(open(S2 / "power_inputs.json", encoding="utf-8"))
F["seed_sd_hygiene"] = {m: pin["seed_sd"]["hygiene"][m] for m in ("crpss", "dir")}
say(f"  within-fold seed sd, today's network (funnel set B, 3 seeds x 5 folds): crpss "
    f"{F['seed_sd_hygiene']['crpss']:.4f}, dir {F['seed_sd_hygiene']['dir']:.4f}")
rr = {"crpss": [], "dir": []}
for p in sorted(glob.glob(str(NT312 / "store_N*" / "scenarios" / "*" / "*" / "result.json"))):
    s = json.load(open(p, encoding="utf-8"))["scores"]
    rr["crpss"].append(s["h1/variance/crpss"])
    rr["dir"].append(sum(s[f"h{i}/direction/auc"] for i in range(3)) / 3)
F["run_to_run_served_epoch_2"] = {m: {"values": v, "range": float(np.ptp(v)), "sd": float(np.std(v, ddof=1))}
                                  for m, v in rr.items()}
say(f"  fast path, 3 runs of one cell at served epoch 2 (nt312_determinism): h1 CRPSS range "
    f"{F['run_to_run_served_epoch_2']['crpss']['range']:.4f} (sd {F['run_to_run_served_epoch_2']['crpss']['sd']:.4f}), "
    f"dir range {F['run_to_run_served_epoch_2']['dir']['range']:.4f}")
out["F_noise"] = F

# ---------------------------------------------------------------- G. the choice rule, simulated
say()
say("## G. The per-arm choice rule, simulated (40,000 draws per row)")
say("  d_L,f = C(L, f) - C(1e-3, f); qualify(L): mean >= 0.005 and the 95% t lower bound > 0; none -> 1e-3;")
say("  one -> it; both -> 2.5e-4 only if the 95% t lower bound of d_2.5e-4 - d_5e-4 is above 0, else 5e-4.")
say("  Noise: independent per cell, sd_d / sqrt(2), so sd(d_L) = sd_d and corr(d_5e-4, d_2.5e-4) = 0.5.")


def tlo(x, n):
    m = x.mean(1)
    se = x.std(1, ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.975, n - 1)
    return m, m - t * se


def simulate(g2, g3, sd_d, n, draws=40_000, seed=7):
    rng = np.random.default_rng(seed)
    s = sd_d / np.sqrt(2)
    e1, e2, e3 = (rng.normal(0, s, (draws, n)) for _ in range(3))
    d2, d3 = g2 + e2 - e1, g3 + e3 - e1
    m2, lo2 = tlo(d2, n)
    m3, lo3 = tlo(d3, n)
    q2, q3 = (m2 >= DELTA) & (lo2 > 0), (m3 >= DELTA) & (lo3 > 0)
    _, lo32 = tlo(d3 - d2, n)
    pick3 = (q3 & ~q2) | (q3 & q2 & (lo32 > 0))
    pick2 = q2 & ~pick3
    keep = ~(pick2 | pick3)
    return {"keep_1e-3": float(keep.mean()), "5e-4": float(pick2.mean()), "2.5e-4": float(pick3.mean()),
            "qualify_5e-4": float(q2.mean()), "qualify_2.5e-4": float(q3.mean())}


G = []
scen = [(0.0, 0.0), (0.0025, 0.005), (0.005, 0.0), (0.005, 0.010), (0.010, 0.005), (0.010, 0.010), (0.010, 0.020),
        (0.015, 0.015), (-0.005, -0.010)]
for sd_d in (0.002, 0.004, 0.0082):
    for n in (5, 7):
        for g2, g3 in scen:
            r = simulate(g2, g3, sd_d, n)
            r.update({"sd_d": sd_d, "n": n, "gain_5e-4": g2, "gain_2.5e-4": g3})
            G.append(r)
            say(f"  sd_d {sd_d:.4f} n {n}: true gains 5e-4 {g2:+.4f}, 2.5e-4 {g3:+.4f} -> P(keep 1e-3) "
                f"{r['keep_1e-3']:.2f}, P(5e-4) {r['5e-4']:.2f}, P(2.5e-4) {r['2.5e-4']:.2f}")
out["G_choice_rule"] = G

# ---------------------------------------------------------------- H. stage 3's power against the true effect
say()
say("## H. A 5-fold x 3-seed stage 3 (NT-032's rule: confirmed when the 95% lower bound is >= +0.010)")
s3 = json.load(open(S2 / "stage3_power.json", encoding="utf-8"))
s_int, s_seed = s3["interaction_sd"], s3["seed_sd"]
H = []
rng = np.random.default_rng(11)
for n_folds, k in ((5, 3),):
    sd = float(np.sqrt(s_int ** 2 + 2 * s_seed ** 2 / k))
    t = stats.t.ppf(0.975, n_folds - 1)
    for true in (0.010, 0.0125, 0.015, 0.0175, 0.020, 0.025):
        dd = rng.normal(true, sd, size=(100_000, n_folds))
        lo = dd.mean(1) - t * dd.std(1, ddof=1) / np.sqrt(n_folds)
        H.append({"folds": n_folds, "seeds": k, "fold_sd": sd, "true_effect": true,
                  "p_confirm": float((lo >= STAGE3_EFFECT).mean())})
        say(f"  true effect {true:+.4f}: P(confirm) {H[-1]['p_confirm']:.3f} (fold sd {sd:.4f}; interaction sd "
            f"{s_int:.4f}, seed sd {s_seed:.4f}, from nt107_nt395_s2)")
out["H_stage3_power"] = H

json.dump(out, open(HERE / "spec_inputs.json", "w", encoding="utf-8"), indent=1)
(HERE / "spec_inputs.txt").write_text("\n".join(txt) + "\n", encoding="utf-8", newline="\n")
