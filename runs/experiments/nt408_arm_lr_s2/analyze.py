"""nt408_arm_lr_s2 analysis (CPU only, no TensorFlow), written before any GPU cell: SPEC "Metrics", "The choice rule",
"What the screen can claim", "The output for NT-107's stage 3" and "The material line". It runs once, after the
driver's last fold.

Run: PYTHONIOENCODING=utf-8 python analyze.py
Reads:
- the new cells: <worktree>/runs/scenarios/nt408_arm_lr_s2/ (light files; predictions_oos.npz is machine-local);
- the LR 1e-3 cells: nt107_nt395_s2's results.json (runs/experiments/nt107_nt395_s2/, the same definitions) and their
  light run files (runs/scenarios/nt107_nt395_s2/<run>/);
- the material line: the newest rescore of nt408_arm_lr_s2_cost (the new cells) and nt107_nt395_s2's rescore
  nt107_nt395_s2_cost-20261205T080047Z (the 1e-3 rows; the same two entries).
Writes results.json and tables.txt next to this file.

Before anything is computed, each new cell's config.yaml must equal the stored 1e-3 cell's of its arm and fold in every
key but LR, MODEL_PATH, SCALER_PATH, ARTIFACTS_DIR and (only for a variant the scenario sets it on, the SPEC's overfit
exception) PREFLIGHT; a difference stops the analysis.
"""
import csv
import glob
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
NEW = WT / "runs/scenarios/nt408_arm_lr_s2"
OLD = WT / "runs/scenarios/nt107_nt395_s2"
S2 = WT / "runs/experiments/nt107_nt395_s2"
S2_RESCORE = OLD / "rescore" / "nt107_nt395_s2_cost-20261205T080047Z" / "cells.csv"
SCEN = yaml.safe_load((WT / "configs/scenarios/nt408_arm_lr_s2.yaml").read_text(encoding="utf-8"))
FOLDS = SCEN["folds"]
ARMS = ("control", "window_sigma")
LRS = ("1e-3", "5e-4", "2.5e-4")
LOWER = LRS[1:]
LR_VALUE = {"1e-3": 1e-3, "5e-4": 5e-4, "2.5e-4": 2.5e-4}
VARIANT = {("control", "5e-4"): "control_lr5e4", ("control", "2.5e-4"): "control_lr2p5e4",
           ("window_sigma", "5e-4"): "window_sigma_lr5e4", ("window_sigma", "2.5e-4"): "window_sigma_lr2p5e4"}
DELTA = 0.005           # the minimum gain in h1 CRPSS (SPEC "The choice rule" 1)
GUARD = -0.005          # the direction guard: fails if the upper bound of the dir difference is below this
COLLAPSE_DISP = 0.05    # no collapse: h1 sigma_dispersion at least this
MIN_FOLDS = 5
STAGE3_EFFECT = 0.010   # NT-107's minimum effect; a stage 3 confirms when its 95% lower bound is at least this
CONFIG_FREE = {"LR", "MODEL_PATH", "SCALER_PATH", "ARTIFACTS_DIR"}
INFRA = ("MemoryError", "ResourceExhaustedError", "_ArrayMemoryError", "paging file", "Файл подкачки",
         "3221225477", "3221225725", "infrastructure_error", "OOM", "CUDA_ERROR_OUT_OF_MEMORY")
SECONDARY = ("served", "ran", "best_val_loss", "val_crps_h1_served", "crpss_h0", "crpss_h2", "size", "ldisp", "adisp",
             "cov90_h1", "sigma_dispersion_h1", "ref_rv_gauss_crpss_h1", "ref_har_crpss_h1", "sec_per_step_med",
             "wall_s")


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean()) if n else float("nan")
    if n < 2:
        return {"mean": m, "lo": float("nan"), "hi": float("nan"), "sd": float("nan"), "n": n,
                "pos": int((x > 0).sum()), "p": float("nan")}
    sd = float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    t = float(stats.t.ppf(0.975, n - 1))
    p = float(2 * stats.t.sf(abs(m / se), n - 1)) if se > 0 else float("nan")
    return {"mean": m, "lo": m - t * se, "hi": m + t * se, "sd": sd, "n": n, "pos": int((x > 0).sum()), "p": p}


def is_infra(r):
    txt = json.dumps(r.get("error") or "") + json.dumps(r.get("report") or "")
    return any(s in txt for s in INFRA)


def spearman_size(z, i):
    y = np.asarray(z["y"], float)[:, i]
    sig = np.sqrt(np.maximum(np.asarray(z[f"variance_scaled__h{i}"], float), 0.0)) * float(z["pred_scale"])
    return float(stats.spearmanr(sig, np.abs(y)).correlation), y, sig


def run_file_values(d: Path):
    """What the SPEC reads from a cell's light files, the same for a stored and a new cell."""
    res = json.load(open(d / "result.json", encoding="utf-8"))
    st = json.load(open(d / "status.json", encoding="utf-8"))
    s = res.get("scores") or {}
    with open(d / "training_log.csv", encoding="utf-8") as fh:
        log = list(csv.DictReader(fh))
    served = int(st["weights_epoch"])
    val = [float(r["val_loss"]) for r in log]
    pm_path = d / "artifacts" / "calibration" / "pipeline_meta.json"
    pm = json.load(open(pm_path, encoding="utf-8")) if pm_path.exists() else {}
    pf_path = d / "preflight.json"
    pf = json.load(open(pf_path, encoding="utf-8")) if pf_path.exists() else {}
    ep = [json.loads(x) for x in open(d / "metrics.jsonl", encoding="utf-8") if x.strip()]
    sps = [float(e["sec_per_step"]) for e in ep if e.get("sec_per_step") is not None and int(e.get("epoch", 0)) >= 2]
    # censored by EPOCHS: served after epoch EPOCHS - EARLY (14 - 6), so the 6-epoch patience could not run out
    return {"run": d.name, "status": res.get("status"), "served": served, "ran": int(st["epochs_completed"]),
            "censored": served > 14 - 6, "best_val_loss": min(val),
            "val_crps_h1_served": float(log[served - 1]["val_crps_h1"]),
            "crpss": float(s["h1/variance/crpss"]), "dir": float(np.mean([s[f"h{i}/direction/auc"] for i in range(3)])),
            "crpss_h0": float(s["h0/variance/crpss"]), "crpss_h2": float(s["h2/variance/crpss"]),
            "cov90_h1": float(s.get("h1/variance/coverage90", float("nan"))),
            "sigma_dispersion_h1": float(s.get("h1/variance/sigma_dispersion", float("nan"))),
            "ref_rv_gauss_crpss_h1": float(s.get("baseline/rv_gauss/h1/variance/crpss", float("nan"))),
            "ref_har_crpss_h1": float(s.get("baseline/har/h1/variance/crpss", float("nan"))),
            "direction_signal": pm.get("direction_signal"),
            "preflight_mode": pf.get("mode"), "preflight_passed": pf.get("passed"),
            "sec_per_step_med": float(statistics.median(sps)) if sps else float("nan"),
            "wall_s": res.get("wall_s")}


def npz_values(d: Path):
    """size and the dispersion from predictions_oos.npz (nt107_nt395_s2's definitions)."""
    z = np.load(d / "predictions_oos.npz", allow_pickle=True)
    size1, y1, sig1 = spearman_size(z, 1)
    r2 = (y1 - np.asarray(z["delta_raw__h1"], float)) ** 2
    ld = float(np.log(r2.mean() / (sig1 ** 2).mean()))
    return {"size": size1, "ldisp": ld, "adisp": abs(ld)}


def load_stored():
    """The LR 1e-3 cells: nt107_nt395_s2's results.json values, the light run files for the rest."""
    s2 = json.load(open(S2 / "results.json", encoding="utf-8"))
    out = {a: {} for a in ARMS}
    for a in ARMS:
        for f in FOLDS:
            c = s2["cells"][a].get(str(f))
            if c is None:
                continue
            v = run_file_values(OLD / c["run"])
            for k in ("size", "ldisp", "adisp"):
                v[k] = float(c[k])
            assert abs(v["crpss"] - c["crpss"]) < 1e-12 and abs(v["dir"] - c["dir"]) < 1e-12, (a, f)
            out[a][f] = v
    return out


def load_new():
    """The new cells: per (arm, LR) and fold the one done cell; and every failed cell."""
    cells = {(a, lr): {} for a in ARMS for lr in LOWER}
    failed = []
    for (a, lr), var in VARIANT.items():
        for f in FOLDS:
            done = []
            for p in glob.glob(str(NEW / f"*-{var}__f{f}__s0-*" / "result.json")):
                r = json.load(open(p, encoding="utf-8"))
                d = Path(p).parent
                if r.get("status") == "done":
                    done.append(d)
                else:
                    failed.append({"arm": a, "lr": lr, "fold": f, "run": d.name, "status": r.get("status"),
                                   "machine": is_infra(r), "error": str(r.get("error"))[:400]})
            if len(done) > 1:
                raise SystemExit(f"{var} fold {f}: {len(done)} done cells: {done}")
            if done:
                v = run_file_values(done[0])
                v.update(npz_values(done[0]))
                cells[(a, lr)][f] = v
    return cells, failed


def check_configs(stored, new):
    exempt = {var for var, params in SCEN["variants"].items() if "PREFLIGHT" in params}
    checked = 0
    for (a, lr), per in new.items():
        for f, v in per.items():
            mine = yaml.safe_load(open(NEW / v["run"] / "config.yaml", encoding="utf-8"))
            ref = yaml.safe_load(open(OLD / stored[a][f]["run"] / "config.yaml", encoding="utf-8"))
            free = CONFIG_FREE | ({"PREFLIGHT"} if VARIANT[(a, lr)] in exempt else set())
            diff = sorted(k for k in set(mine) | set(ref) if k not in free and mine.get(k) != ref.get(k))
            if diff or float(mine["LR"]) != LR_VALUE[lr]:
                raise SystemExit(f"config check failed: {v['run']} against {stored[a][f]['run']}: {diff}, "
                                 f"LR {mine.get('LR')}")
            checked += 1
    return {"checked": checked, "free_keys": sorted(CONFIG_FREE), "preflight_exempt_variants": sorted(exempt)}


def per_lr(stored, new):
    """{arm: {lr: {fold: values}}} with the stored cells at 1e-3."""
    return {a: {"1e-3": stored[a], **{lr: new[(a, lr)] for lr in LOWER}} for a in ARMS}


def collapse(cells, failed):
    out = {}
    for a in ARMS:
        for lr in LOWER:
            reasons = [f"failed (not the machine) on fold {x['fold']}: {x['status']}" for x in failed
                       if x["arm"] == a and x["lr"] == lr and not x["machine"]]
            reasons += [f"h1 sigma_dispersion {v['sigma_dispersion_h1']:.4f} < {COLLAPSE_DISP} on fold {f}"
                        for f, v in cells[a][lr].items() if not v["sigma_dispersion_h1"] >= COLLAPSE_DISP]
            out[(a, lr)] = reasons
    return out


def choose(cells, arm, folds, coll, min_folds=MIN_FOLDS):
    """The SPEC's choice rule for one arm on ``folds``; returns the record."""
    c = cells[arm]
    F = [f for f in folds if all(f in c[lr] for lr in LRS)]
    rec = {"folds": F, "n": len(F)}
    if len(F) < min_folds:
        rec.update({"choice": None, "outcome": f"no choice: {len(F)} complete folds (fewer than {min_folds})"})
        return rec
    d = {}
    for lr in LOWER:
        dc = [c[lr][f]["crpss"] - c["1e-3"][f]["crpss"] for f in F]
        dd = [c[lr][f]["dir"] - c["1e-3"][f]["dir"] for f in F]
        x, g = tci(dc), tci(dd)
        x["diffs"], g["diffs"] = dc, dd
        gain = x["mean"] >= DELTA and x["lo"] > 0
        guard = not (g["hi"] < GUARD)
        nocoll = not coll[(arm, lr)]
        rec[lr] = {"crpss": x, "dir": g, "gain": bool(gain), "guard_holds": bool(guard), "no_collapse": bool(nocoll),
                   "collapse": coll[(arm, lr)], "qualifies": bool(gain and guard and nocoll),
                   "lower_hurts": bool(x["hi"] < 0)}
        d[lr] = np.asarray(dc)
    q5, q25 = rec["5e-4"]["qualifies"], rec["2.5e-4"]["qualifies"]
    tie = tci(d["2.5e-4"] - d["5e-4"])
    tie["diffs"] = list(d["2.5e-4"] - d["5e-4"])
    rec["d_2.5e-4_minus_d_5e-4"] = tie
    if not q5 and not q25:
        choice = "1e-3"
        if all(rec[lr]["crpss"]["hi"] < DELTA for lr in LOWER):
            outcome = "1e-3 kept: the LR is not a lever here"
        else:
            outcome = "1e-3 kept: undecided"
    elif q5 and not q25:
        choice, outcome = "5e-4", "5e-4 chosen"
    elif q25 and not q5:
        choice, outcome = "2.5e-4", "2.5e-4 chosen"
    else:
        choice = "2.5e-4" if tie["lo"] > 0 else "5e-4"
        outcome = f"{choice} chosen (both qualified)"
    rec.update({"choice": choice, "outcome": outcome,
                "lower_hurts": [lr for lr in LOWER if rec[lr]["lower_hurts"]]})
    return rec


def stage3_power(effect, sd1, s_seed, n_folds=5, k=3, draws=100_000, seed=11):
    """nt107_nt395_s2's stage3_power.py model: fold sd^2 = s_int^2 + 2 s_seed^2 / k, s_int^2 = sd1^2 - 2 s_seed^2."""
    if not (np.isfinite(effect) and np.isfinite(sd1)):
        return {"p_confirm": float("nan")}
    s_int2 = max(sd1 ** 2 - 2 * s_seed ** 2, 0.0)
    sd = float(np.sqrt(s_int2 + 2 * s_seed ** 2 / k))
    rng = np.random.default_rng(seed)
    dd = rng.normal(effect, sd, size=(draws, n_folds))
    lo = dd.mean(1) - stats.t.ppf(0.975, n_folds - 1) * dd.std(1, ddof=1) / np.sqrt(n_folds)
    return {"effect": float(effect), "sd_1seed": float(sd1), "interaction_sd": float(np.sqrt(s_int2)),
            "seed_sd": float(s_seed), "fold_sd": sd, "folds": n_folds, "seeds": k,
            "p_confirm": float((lo >= STAGE3_EFFECT).mean())}


def pair_effect(cells, lc, lw, folds):
    fs = [f for f in folds if f in cells["control"][lc] and f in cells["window_sigma"][lw]]
    d = [cells["window_sigma"][lw][f]["crpss"] - cells["control"][lc][f]["crpss"] for f in fs]
    x = tci(d)
    x.update({"folds": fs, "diffs": d, "lr_control": lc, "lr_window_sigma": lw})
    return x


def effect_cv(cells, coll, rules):
    """Leave one fold out: each fold's LRs chosen by the rule on the other folds (the 5-fold minimum waived)."""
    G = [f for f in rules["control"]["folds"] if f in rules["window_sigma"]["folds"]]
    rows = []
    for f in G:
        rest = [g for g in G if g != f]
        lc = choose(cells, "control", rest, coll, min_folds=2)["choice"] or "1e-3"
        lw = choose(cells, "window_sigma", rest, coll, min_folds=2)["choice"] or "1e-3"
        rows.append({"fold": f, "lr_control": lc, "lr_window_sigma": lw,
                     "diff": cells["window_sigma"][lw][f]["crpss"] - cells["control"][lc][f]["crpss"]})
    x = tci([r["diff"] for r in rows])
    x["per_fold"] = rows
    return x


def material(cells, rules):
    """Net Sharpe, P&L per block, gross edge and trades per (arm, LR) at fee 0 and 10 bps per side, buy-and-hold and
    the random entry, over each arm's complete folds (rescore cells.csv; the 1e-3 rows from nt107_nt395_s2's)."""
    new = sorted(glob.glob(str(NEW / "rescore" / "nt408_arm_lr_s2_cost-*" / "cells.csv")))
    if not new or not S2_RESCORE.exists():
        return None, None
    per = {}
    for path, old in ((S2_RESCORE, True), (Path(new[-1]), False)):
        for row in csv.DictReader(open(path, encoding="utf-8")):
            key = row["cell_key"].split("__f")[0]
            if old:
                if key not in ARMS:
                    continue
                arm, lr = key, "1e-3"
            else:
                inv = {v: k for k, v in VARIANT.items()}
                if key not in inv:
                    continue
                arm, lr = inv[key]
            per[(row["config_id"], arm, lr, int(row["fold"]))] = row
    worst = 0.0
    for (cid, arm, lr, f), row in per.items():
        if cid != "cq_c0" or f not in cells[arm][lr]:
            continue
        base = OLD if lr == "1e-3" else NEW
        s = json.load(open(base / cells[arm][lr][f]["run"] / "result.json", encoding="utf-8"))["scores"]
        for k in ("sharpe_net", "total_return", "n_trades"):
            worst = max(worst, abs(float(row[k]) - float(s[f"backtest/{k}"])))
    out = {"check_c0_reproduces_stored_backtest_max_abs_diff": worst}
    for a in ARMS:
        fs = rules[a]["folds"]
        for lr in LRS:
            for cost, cid in ((0, "cq_c0"), (10, "cq_c10")):
                got = [per.get((cid, a, lr, f)) for f in fs]
                if not fs or any(g is None for g in got):
                    continue
                key = f"{a}@{lr}"
                o = out.setdefault(key, {})
                for name, col in (("sharpe", "sharpe_net"), ("pnl_block", "total_return"), ("trades", "n_trades"),
                                  ("gross_edge_bps", "gross_edge_per_trade_bps"),
                                  ("random_sharpe", "random_same_freq/random_mean_sharpe_net"),
                                  ("random_pnl_block", "random_same_freq/random_mean_total_return"),
                                  ("bh_sharpe", "buy_and_hold/sharpe_net"), ("bh_pnl_block", "buy_and_hold/total_return")):
                    vals = [float(g[col]) for g in got]
                    x = tci(vals)
                    o[f"{name}_c{cost}"] = {"mean": x["mean"], "lo": x["lo"], "hi": x["hi"], "per_fold": vals}
    return out, Path(new[-1]).parent.name


def main():
    stored = load_stored()
    new, failed = load_new()
    cfg_check = check_configs(stored, new)
    cells = per_lr(stored, new)
    coll = collapse(cells, failed)
    rules = {a: choose(cells, a, FOLDS, coll) for a in ARMS}
    s_seed = float(json.load(open(S2 / "power_inputs.json", encoding="utf-8"))["seed_sd"]["hygiene"]["crpss"])
    chosen = {a: rules[a]["choice"] or "1e-3" for a in ARMS}
    e_naive = pair_effect(cells, chosen["control"], chosen["window_sigma"], FOLDS)
    e_cv = effect_cv(cells, coll, rules)
    power = {"at_E_cv": stage3_power(e_cv["mean"], e_naive["sd"], s_seed),
             "at_E_naive": stage3_power(e_naive["mean"], e_naive["sd"], s_seed)}
    matched = {lr: pair_effect(cells, lr, lr, FOLDS) for lr in LRS}
    secondary = {}
    for a in ARMS:
        F = rules[a]["folds"]
        for lr in LRS:
            row = {}
            for m in SECONDARY:
                vals = [cells[a][lr][f][m] for f in F if f in cells[a][lr]]
                row[m] = {"mean": float(np.mean(vals)) if vals else float("nan"),
                          "median": float(np.median(vals)) if vals else float("nan"), "per_fold": vals}
                if lr != "1e-3" and vals and m not in ("served", "ran", "wall_s", "sec_per_step_med"):
                    x = tci([cells[a][lr][f][m] - cells[a]["1e-3"][f][m] for f in F])
                    row[m]["paired_vs_1e-3"] = x
            row["censored_folds"] = [f for f in F if cells[a][lr][f]["censored"]]
            row["direction_signal"] = {str(f): cells[a][lr][f]["direction_signal"] for f in F}
            row["preflight"] = {str(f): [cells[a][lr][f]["preflight_mode"], cells[a][lr][f]["preflight_passed"]]
                                for f in F}
            secondary[f"{a}@{lr}"] = row
    mat, mat_src = material(cells, rules)
    res = {"study": "nt408_arm_lr_s2", "spec": "SPEC.md (2c6e8b62, committed alone)", "folds_order": FOLDS,
           "config_check": cfg_check, "failed_cells": failed,
           "cells": {f"{a}@{lr}": {str(f): v for f, v in cells[a][lr].items()} for a in ARMS for lr in LRS},
           "collapse": {f"{a}@{lr}": r for (a, lr), r in coll.items()},
           "rules": rules, "chosen": {a: {"main_lr": chosen[a], "indicator_lr": 5 * LR_VALUE[chosen[a]],
                                          "outcome": rules[a]["outcome"]} for a in ARMS},
           "E_naive": e_naive, "E_cv": e_cv, "stage3_power": power, "matched_lr_arm_difference": matched,
           "secondary": secondary, "material": mat, "material_source": mat_src,
           "thresholds": {"delta": DELTA, "dir_guard": GUARD, "collapse_sigma_dispersion": COLLAPSE_DISP,
                          "min_folds": MIN_FOLDS, "stage3_effect": STAGE3_EFFECT, "seed_sd": s_seed}}
    json.dump(res, open(HERE / "results.json", "w", encoding="utf-8"), indent=1, default=float)
    L = [f"# nt408_arm_lr_s2 (order {FOLDS}); config check: {cfg_check}", ""]
    for a in ARMS:
        r = rules[a]
        L.append(f"## {a}: folds {r['folds']} -> {r['outcome']}")
        for lr in LOWER:
            if lr in r:
                x, g = r[lr]["crpss"], r[lr]["dir"]
                L.append(f"  {lr:7s} crpss {x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] sd {x['sd']:.4f} "
                         f"pos {x['pos']}/{x['n']} | dir {g['mean']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}] | gain "
                         f"{r[lr]['gain']} guard {r[lr]['guard_holds']} no-collapse {r[lr]['no_collapse']} -> "
                         f"qualifies {r[lr]['qualifies']}")
        for lr in LRS:
            s = secondary[f"{a}@{lr}"]
            L.append(f"  {lr:7s} served {s['served']['per_fold']} ran {s['ran']['per_fold']} censored "
                     f"{s['censored_folds']} best val_loss {s['best_val_loss']['mean']:.4f}")
        L.append("")
    for name, x in (("E_naive", e_naive), ("E_cv", e_cv)):
        L.append(f"{name}: {x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] sd {x['sd']:.4f} n {x['n']}")
    L.append(f"stage-3 power: {json.dumps(power)}")
    for lr, x in matched.items():
        L.append(f"window_sigma - control at {lr}: {x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] n {x['n']}")
    if mat:
        L.append(f"material line ({mat_src}); c0 reproduces the stored backtests to "
                 f"{mat['check_c0_reproduces_stored_backtest_max_abs_diff']:.3g}")
        for key, o in mat.items():
            if not isinstance(o, dict):
                continue
            for c in (0, 10):
                s, p = o.get(f"sharpe_c{c}"), o.get(f"pnl_block_c{c}")
                if s and p:
                    L.append(f"  {key:22s} {c:2d} bps net Sharpe {s['mean']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] "
                             f"P&L/block {100 * p['mean']:+.2f}% trades {o[f'trades_c{c}']['mean']:.0f}")
    (HERE / "tables.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
