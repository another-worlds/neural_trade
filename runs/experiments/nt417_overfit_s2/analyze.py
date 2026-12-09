"""nt417_overfit_s2 analysis (CPU only, no TensorFlow), written before any GPU cell: SPEC "The primary is scored on one
yardstick for every arm", "Metrics", "The pass rule", "What the screen can claim", "The output (per arm)" and "The
material line". It runs once, after the driver's last cell, and reads set A's dev blocks only.

Run: PYTHONIOENCODING=utf-8 python analyze.py
Reads:
- the new cells: <worktree>/runs/scenarios/nt417_overfit_s2/ (light files; predictions_oos.npz is machine-local), and
  cells_wall.tsv / machine_log.tsv next to this file (the cost);
- the stored control cells: nt107_nt395_s2's results.json (runs/experiments/nt107_nt395_s2/, the same definitions of
  size, ldisp and adisp) and their light run files (runs/scenarios/nt107_nt395_s2/<run>/);
- the material line: the newest rescore of nt417_overfit_s2_cost (the new cells) and nt107_nt395_s2's rescore
  nt107_nt395_s2_cost-20261205T080047Z (the stored control folds; the same two entries);
- spec_inputs.json (the block arithmetic for folds -7 and -3).
Writes results.json and tables.txt next to this file.

Before any number, the checks of SPEC "Checked again by the analysis" (config, blocks, references, yardstick); a failed
check stops the analysis (exit 3).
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
NEW = WT / "runs/scenarios/nt417_overfit_s2"
OLD = WT / "runs/scenarios/nt107_nt395_s2"
S2 = WT / "runs/experiments/nt107_nt395_s2"
S2_RESCORE = OLD / "rescore" / "nt107_nt395_s2_cost-20261205T080047Z" / "cells.csv"
SPEC_IN = json.load(open(HERE / "spec_inputs.json", encoding="utf-8"))
ARMS = ("train90", "compact", "train60")
FOLDS = (-10, -9, -8, -7, -6, -5, -4, -3, -2)
STORED_FOLDS = (-10, -9, -8, -6, -5, -4, -2)
NEW_CONTROL_FOLDS = (-7, -3)
TRAIN_OF = {"control": 43200, "compact": 43200, "train60": 86400, "train90": 129600}
STEPS_OF = {"control": 43, "compact": 43, "train60": 85, "train90": 127}
ARM_KEYS = {"train90": {"TRAIN_MINUTES", "FOLD_STARTS"}, "train60": {"TRAIN_MINUTES", "FOLD_STARTS"},
            "compact": {"ATTENTION_MODE", "HEAD_POOL"}, "control": set()}
PATHS = {"MODEL_PATH", "SCALER_PATH", "ARTIFACTS_DIR"}
DELTA = 0.010           # the minimum effect in crpss_c (SPEC "The pass rule" 1)
GUARD = -0.005          # the direction guard: fails if the upper bound of g is below this
COLLAPSE_DISP = 0.05    # no collapse: h1 sigma_dispersion at least this
MIN_FOLDS = 5
EPOCHS, EARLY = 14, 6
INFRA = ("MemoryError", "ResourceExhaustedError", "_ArrayMemoryError", "paging file", "Файл подкачки",
         "3221225477", "3221225725", "infrastructure_error", "OOM", "CUDA_ERROR_OUT_OF_MEMORY", "out of memory")
SECONDARY = ("served", "served_steps", "ran", "crpss_c_h0", "crpss_c_h2", "size", "ldisp", "adisp", "auc_h0", "auc_h1",
             "auc_h2", "cov90_h1", "sigma_dispersion_h1", "ref_rv_gauss_crpss_c_h1", "ref_har_crpss_c_h1",
             "fit_val_served_over_e1", "fit_val_stop_over_served", "fit_train_stop_over_e1", "train_dir_e1",
             "train_dir_stop", "val_dir_e1", "val_dir_stop", "pred_scale", "sec_per_step_med", "epoch_s_med", "wall_s")
PAIRED = ("crpss_c_h0", "crpss_c_h2", "size", "ldisp", "adisp", "auc_h0", "auc_h1", "auc_h2", "cov90_h1",
          "sigma_dispersion_h1")


class CheckFailed(SystemExit):
    pass


def fail(msg):
    raise CheckFailed(f"CHECK FAILED: {msg}")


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
    txt = json.dumps(r.get("error") or "", ensure_ascii=False) + json.dumps(r.get("report") or "", ensure_ascii=False)
    return any(s in txt for s in INFRA)


def steps_per_epoch(d: Path):
    """Training steps per epoch, measured from steps.jsonl: a row of epoch e >= 1 at batch b has step = e x spe + b.
    None when the file is missing, has no row past epoch 0, or its rows disagree."""
    p = d / "steps.jsonl"
    if not p.exists():
        return None
    got = set()
    for x in open(p, encoding="utf-8"):
        if not x.strip():
            continue
        r = json.loads(x)
        e, b, s = int(r.get("epoch", 0)), r.get("batch"), r.get("step")
        if e >= 1 and b is not None and s is not None:
            q, rem = divmod(int(s) - int(b), e)
            got.add(q if rem == 0 else -1)
    return got.pop() if len(got) == 1 and -1 not in got else None


def read_cell(d: Path, arm: str):
    """Everything the SPEC reads from one cell's light files (the same for a stored and a new cell)."""
    res = json.load(open(d / "result.json", encoding="utf-8"))
    st = json.load(open(d / "status.json", encoding="utf-8"))
    ev = json.load(open(d / "eval_report_dev.json", encoding="utf-8"))
    meta = json.load(open(d / "meta.json", encoding="utf-8"))
    s = res.get("scores") or {}
    with open(d / "training_log.csv", encoding="utf-8") as fh:
        tl = list(csv.DictReader(fh))
    served = int(st["weights_epoch"])
    i_s, i_e = served - 1, len(tl) - 1
    am_path = d / "artifacts" / "meta.json"
    am = json.load(open(am_path, encoding="utf-8")) if am_path.exists() else {}
    pm_path = d / "artifacts" / "calibration" / "pipeline_meta.json"
    pm = json.load(open(pm_path, encoding="utf-8")) if pm_path.exists() else {}
    pf_path = d / "preflight.json"
    pf = json.load(open(pf_path, encoding="utf-8")) if pf_path.exists() else {}
    ep = [json.loads(x) for x in open(d / "metrics.jsonl", encoding="utf-8") if x.strip()]
    sps = [float(e["sec_per_step"]) for e in ep if e.get("sec_per_step") is not None and int(e.get("epoch", 0)) >= 1]
    eps = [float(e["epoch_seconds"]) for e in ep if e.get("epoch_seconds") is not None and int(e.get("epoch", 0)) >= 1]
    hz = ev["model"]["horizons"]
    bl = ev["baselines"]
    spe = steps_per_epoch(d)
    v = {"run": d.name, "status": res.get("status"), "served": served, "steps_per_epoch": spe,
         "served_steps": served * (spe if spe is not None else STEPS_OF[arm]),
         "ran": int(st["epochs_completed"]), "served_e1": served == 1, "censored": served > EPOCHS - EARLY,
         "crps": {i: float(hz[f"h{i}"]["variance"]["crps"]) for i in range(3)},
         "const_var_crps": {i: float(bl["const_var"]["horizons"][f"h{i}"]["variance"]["crps"]) for i in range(3)},
         "rv_gauss_crps": {i: float(bl["rv_gauss"]["horizons"][f"h{i}"]["variance"]["crps"]) for i in range(3)},
         "har_crps": {i: float(bl["har"]["horizons"][f"h{i}"]["variance"]["crps"]) for i in range(3)},
         "stored_crpss": {i: float(s[f"h{i}/variance/crpss"]) for i in range(3)},
         "dir": float(np.mean([s[f"h{i}/direction/auc"] for i in range(3)])),
         **{f"auc_h{i}": float(s[f"h{i}/direction/auc"]) for i in range(3)},
         "cov90_h1": float(s.get("h1/variance/coverage90", float("nan"))),
         "sigma_dispersion_h1": float(s.get("h1/variance/sigma_dispersion", float("nan"))),
         "fit_val_served_over_e1": float(tl[i_s]["val_crps_h1"]) / float(tl[0]["val_crps_h1"]),
         "fit_val_stop_over_served": float(tl[i_e]["val_crps_h1"]) / float(tl[i_s]["val_crps_h1"]),
         "fit_train_stop_over_e1": float(tl[i_e]["crps_h1"]) / float(tl[0]["crps_h1"]),
         "train_dir_e1": float(tl[0]["dir_loss"]), "train_dir_stop": float(tl[i_e]["dir_loss"]),
         "val_dir_e1": float(tl[0]["val_dir_loss"]), "val_dir_stop": float(tl[i_e]["val_dir_loss"]),
         "pred_scale": float(am.get("pred_scale", float("nan"))),
         "lambdas": am.get("lambda_values_final"), "direction_signal": pm.get("direction_signal"),
         "preflight_mode": pf.get("mode"), "preflight_passed": pf.get("passed"),
         "preflight_findings": [{k: f.get(k) for k in ("kind", "level", "field")} for f in (pf.get("findings") or [])],
         "sec_per_step_med": float(statistics.median(sps)) if sps else float("nan"),
         "epoch_s_med": float(statistics.median(eps)) if eps else float("nan"),
         "wall_s": float(res.get("wall_s") or float("nan")), "blocks": meta.get("blocks") or {}}
    return v


def npz_values(d: Path):
    """size and the dispersion from predictions_oos.npz (nt107_nt395_s2's definitions, as nt408_arm_lr_s2's)."""
    z = np.load(d / "predictions_oos.npz", allow_pickle=True)
    y = np.asarray(z["y"], float)[:, 1]
    sig = np.sqrt(np.maximum(np.asarray(z["variance_scaled__h1"], float), 0.0)) * float(z["pred_scale"])
    size = float(stats.spearmanr(sig, np.abs(y)).correlation)
    r2 = (y - np.asarray(z["delta_raw__h1"], float)) ** 2
    ld = float(np.log(r2.mean() / (sig ** 2).mean()))
    return {"size": size, "ldisp": ld, "adisp": abs(ld)}


def load_cells():
    """{arm: {fold: values}} for control (stored and new) and the arms; and every cell that did not end done."""
    s2 = json.load(open(S2 / "results.json", encoding="utf-8"))
    cells = {a: {} for a in ("control",) + ARMS}
    for f in STORED_FOLDS:
        c = s2["cells"]["control"][str(f)]
        v = read_cell(OLD / c["run"], "control")
        for k in ("size", "ldisp", "adisp"):
            v[k] = float(c[k])
        if abs(v["stored_crpss"][1] - c["crpss"]) > 1e-12 or abs(v["dir"] - c["dir"]) > 1e-12:
            fail(f"stored control f{f}: the light files disagree with nt107_nt395_s2's results.json")
        v["source"] = "nt107_nt395_s2"
        cells["control"][f] = v
    failed = []
    for arm in ("control",) + ARMS:
        for f in FOLDS:
            done = []
            for p in sorted(glob.glob(str(NEW / f"*-{arm}__f{f}__s0-*" / "result.json"))):
                r = json.load(open(p, encoding="utf-8"))
                d = Path(p).parent
                if r.get("status") == "done":
                    done.append(d)
                else:
                    failed.append({"arm": arm, "fold": f, "run": d.name, "status": r.get("status"),
                                   "machine": is_infra(r), "error": str(r.get("error"))[:400]})
            if len(done) > 1:
                fail(f"{arm} f{f}: {len(done)} done cells: {done}")
            if done:
                if arm == "control" and f in STORED_FOLDS:
                    fail(f"a new control cell on a stored fold: {done[0].name}")
                v = read_cell(done[0], arm)
                v.update(npz_values(done[0]))
                v["source"] = "nt417_overfit_s2"
                cells[arm][f] = v
    return cells, failed


def config_of(v):
    base = NEW if v["source"] == "nt417_overfit_s2" else OLD
    return yaml.safe_load(open(base / v["run"] / "config.yaml", encoding="utf-8"))


def check_all(cells, exempt_preflight):
    """SPEC "Checked again by the analysis": config, blocks, references, yardstick."""
    rec = {"config": 0, "blocks": 0, "references": 0, "yardstick": 0}
    ref_ctrl = config_of(cells["control"][-8])
    for arm, per in cells.items():
        for f, v in per.items():
            mine = config_of(v)
            if arm == "control":
                if v["source"] == "nt107_nt395_s2":
                    continue
                ref, free = ref_ctrl, PATHS | {"FOLD_INDEX"}
                if mine.get("FOLD_INDEX") != f:
                    fail(f"control f{f}: FOLD_INDEX {mine.get('FOLD_INDEX')}")
            else:
                if f not in cells["control"]:
                    continue
                ref = config_of(cells["control"][f])
                free = ARM_KEYS[arm] | PATHS | ({"PREFLIGHT"} if arm in exempt_preflight else set())
            diff = sorted(k for k in set(mine) | set(ref) if k not in free and mine.get(k) != ref.get(k))
            if diff:
                fail(f"config: {v['run']} against {ref.get('MODEL_PATH')}: {diff}")
            if arm != "control" and int(float(mine["TRAIN_MINUTES"])) != TRAIN_OF[arm]:
                fail(f"config: {v['run']} TRAIN_MINUTES {mine['TRAIN_MINUTES']}")
            rec["config"] += 1
    # blocks: the new control cells against the block arithmetic; every arm cell against its fold's control
    for f in NEW_CONTROL_FOLDS:
        if f not in cells["control"]:
            continue
        b = cells["control"][f]["blocks"]
        si = SPEC_IN["folds"][str(f)]
        if [b["test"]["first_timestamp"][:16], b["test"]["last_timestamp"][:16]] != si["oos"] or \
                b["train"]["last_timestamp"][:16] != si["train_last"] or b["train"]["n"] != 43200:
            fail(f"blocks: control f{f} against spec_inputs.json: {b}")
        rec["blocks"] += 1
    for arm in ARMS:
        for f, v in cells[arm].items():
            if f not in cells["control"]:
                continue
            b, c = v["blocks"], cells["control"][f]["blocks"]
            for k in ("val", "cal", "test"):
                if any(b[k][q] != c[k][q] for q in ("start", "stop", "n", "n_dropped", "first_timestamp",
                                                     "last_timestamp")):
                    fail(f"blocks: {v['run']} {k} {b[k]} != control's {c[k]}")
            if b["train"]["n"] != TRAIN_OF[arm] or b["train"]["n_dropped"] != 0 or \
                    b["train"]["last_timestamp"] != c["train"]["last_timestamp"]:
                fail(f"blocks: {v['run']} train {b['train']} against control's {c['train']}")
            rec["blocks"] += 1
            for ref in ("rv_gauss_crps", "har_crps"):
                a, cc = v[ref][1], cells["control"][f][ref][1]
                if abs(a - cc) > 1e-9 * abs(cc):
                    fail(f"references: {v['run']} {ref} h1 {a} != control's {cc}")
            rec["references"] += 1
    for arm in ("control", "compact"):
        for f, v in cells[arm].items():
            if f not in cells["control"]:
                continue
            c = 1 - v["crps"][1] / cells["control"][f]["const_var_crps"][1]
            if abs(c - v["stored_crpss"][1]) > 1e-12:
                fail(f"yardstick: {v['run']} crpss_c {c} != stored {v['stored_crpss'][1]}")
            rec["yardstick"] += 1
    return rec


def add_yardstick(cells):
    """crpss_c at h0-h2 and the references' crpss_c, all on control's 30-day const_var of the fold."""
    for per in cells.values():
        for f, v in per.items():
            if f not in cells["control"]:
                continue
            cv = cells["control"][f]["const_var_crps"]
            for i in range(3):
                v[f"crpss_c_h{i}"] = 1 - v["crps"][i] / cv[i]
            v["crpss_c"] = v["crpss_c_h1"]
            v["ref_rv_gauss_crpss_c_h1"] = 1 - v["rv_gauss_crps"][1] / cv[1]
            v["ref_har_crpss_c_h1"] = 1 - v["har_crps"][1] / cv[1]
            v["const_var_ratio_h1"] = v["const_var_crps"][1] / cv[1]


def collapse(cells, failed):
    out = {}
    for arm in ARMS:
        reasons = [f"failed (not the machine) on fold {x['fold']}: {x['status']}" for x in failed
                   if x["arm"] == arm and not x["machine"]]
        reasons += [f"h1 sigma_dispersion {v['sigma_dispersion_h1']:.4f} < {COLLAPSE_DISP} on fold {f}"
                    for f, v in cells[arm].items() if not v["sigma_dispersion_h1"] >= COLLAPSE_DISP]
        out[arm] = reasons
    return out


PLANNED = {"train90": (-8, -7, -6, -5, -4, -3, -2), "compact": FOLDS, "train60": (-9, -8, -7, -6, -5, -4, -3, -2)}


def outcome(cells, arm, coll):
    F = [f for f in FOLDS if f in cells[arm] and f in cells["control"]]
    rec = {"folds": F, "n": len(F), "missing": [f for f in PLANNED[arm] if f not in F],
           "missing_control": [f for f in PLANNED[arm] if f in cells[arm] and f not in cells["control"]]}
    if len(F) < MIN_FOLDS:
        rec.update({"outcome": None, "label": f"no outcome: {len(F)} complete folds (fewer than {MIN_FOLDS})"})
        return rec
    d = [cells[arm][f]["crpss_c"] - cells["control"][f]["crpss_c"] for f in F]
    g = [cells[arm][f]["dir"] - cells["control"][f]["dir"] for f in F]
    x, y = tci(d), tci(g)
    x["diffs"], y["diffs"] = d, g
    gain = x["mean"] >= DELTA and x["lo"] > 0
    guard = not (y["hi"] < GUARD)
    nocoll = not coll[arm]
    if gain and guard and nocoll:
        out, label = "pass", "pass"
    elif x["hi"] < 0:
        out, label = "reversed", "reversed"
    else:
        out = "stopped"
        label = "stopped: not a lever at +0.010" if x["hi"] < DELTA else "stopped: undecided"
    rec.update({"d": x, "g": y, "gain": bool(gain), "guard_holds": bool(guard), "no_collapse": bool(nocoll),
                "collapse": coll[arm], "outcome": out, "label": label})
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
            "p_confirm": float((lo >= DELTA).mean())}


def secondaries(cells, rules):
    out = {}
    for arm in ARMS:
        F = rules[arm]["folds"]
        if not F:
            continue
        for who in (arm, "control"):
            row = {}
            for m in SECONDARY:
                vals = [cells[who][f][m] for f in F if m in cells[who][f]]
                row[m] = {"mean": float(np.mean(vals)) if vals else float("nan"),
                          "median": float(np.median(vals)) if vals else float("nan"), "per_fold": vals}
                if who == arm and m in PAIRED:
                    row[m]["paired_vs_control"] = tci([cells[arm][f][m] - cells["control"][f][m] for f in F])
            row["served_e1_count"] = sum(cells[who][f]["served_e1"] for f in F)
            row["censored_folds"] = [f for f in F if cells[who][f]["censored"]]
            row["direction_signal"] = {str(f): cells[who][f]["direction_signal"] for f in F}
            row["preflight"] = {str(f): [cells[who][f]["preflight_mode"], cells[who][f]["preflight_passed"],
                                         cells[who][f]["preflight_findings"]] for f in F}
            out[f"{who}@{arm}_folds"] = row
        if arm.startswith("train"):
            out[f"yardstick_{arm}"] = {
                "stored_crpss_h1": [cells[arm][f]["stored_crpss"][1] for f in F],
                "crpss_c_h1": [cells[arm][f]["crpss_c"] for f in F],
                "shift_stored_minus_c": tci([cells[arm][f]["stored_crpss"][1] - cells[arm][f]["crpss_c"] for f in F]),
                "const_var_ratio_h1": [cells[arm][f]["const_var_ratio_h1"] for f in F]}
    return out


def levels(cells, rules):
    """crpss_c of the arm, control, rv_gauss and HAR on each arm's folds (one yardstick), and the share of control's gap
    to HAR that the arm closes."""
    out = {}
    for arm in ARMS:
        F = rules[arm]["folds"]
        if not F:
            continue
        a = [cells[arm][f]["crpss_c"] for f in F]
        c = [cells["control"][f]["crpss_c"] for f in F]
        rv = [cells["control"][f]["ref_rv_gauss_crpss_c_h1"] for f in F]
        har = [cells["control"][f]["ref_har_crpss_c_h1"] for f in F]
        gap = float(np.mean(har) - np.mean(c))
        out[arm] = {"folds": F, "arm": tci(a), "control": tci(c), "rv_gauss": tci(rv), "har": tci(har),
                    "control_gap_to_har": gap,
                    "share_of_gap_closed": float((np.mean(a) - np.mean(c)) / gap) if gap else float("nan")}
    return out


def material(cells, rules):
    """The default strategy at fee 0 and 10 bps per side, buy-and-hold and the random entry, per arm on its complete
    folds with control on the same folds (rescore cells.csv; the stored control folds from nt107_nt395_s2's)."""
    new = sorted(glob.glob(str(NEW / "rescore" / "nt417_overfit_s2_cost-*" / "cells.csv")))
    if not new or not S2_RESCORE.exists():
        return None, None
    per = {}
    for path, old in ((S2_RESCORE, True), (Path(new[-1]), False)):
        for row in csv.DictReader(open(path, encoding="utf-8")):
            arm = row["cell_key"].split("__f")[0]
            f = int(row["fold"])
            if old and not (arm == "control" and f in STORED_FOLDS):
                continue
            if not old and arm not in ("control",) + ARMS:
                continue
            per[(row["config_id"], arm, f)] = row
    worst = 0.0
    for (cid, arm, f), row in per.items():
        if cid != "cq_c0" or f not in cells[arm]:
            continue
        base = NEW if cells[arm][f]["source"] == "nt417_overfit_s2" else OLD
        s = json.load(open(base / cells[arm][f]["run"] / "result.json", encoding="utf-8"))["scores"]
        for k in ("sharpe_net", "total_return", "n_trades"):
            worst = max(worst, abs(float(row[k]) - float(s[f"backtest/{k}"])))
    out = {"check_c0_reproduces_stored_backtest_max_abs_diff": worst}
    for arm in ARMS:
        F = rules[arm]["folds"]
        if not F:
            continue
        for cost, cid in ((0, "cq_c0"), (10, "cq_c10")):
            for who, key in ((arm, arm), ("control", f"control@{arm}")):
                got = [per.get((cid, who, f)) for f in F]
                if any(g is None for g in got):
                    continue
                o = out.setdefault(key, {})
                sh = tci([float(g["sharpe_net"]) for g in got])
                pl = tci([float(g["total_return"]) for g in got])
                o[f"sharpe_c{cost}"] = {"point": sh["mean"], "lo": sh["lo"], "hi": sh["hi"],
                                        "per_fold": [float(g["sharpe_net"]) for g in got]}
                o[f"pnl_block_c{cost}"] = {"mean": pl["mean"], "lo": pl["lo"], "hi": pl["hi"],
                                           "per_fold": [float(g["total_return"]) for g in got]}
                o[f"trades_block_c{cost}"] = tci([float(g["n_trades"]) for g in got])["mean"]
                ge = tci([float(g["gross_edge_per_trade_bps"]) for g in got])
                o[f"gross_edge_bps_c{cost}"] = {"mean": ge["mean"], "lo": ge["lo"], "hi": ge["hi"]}
                rs = tci([float(g["random_same_freq/random_mean_sharpe_net"]) for g in got])
                rp = tci([float(g["random_same_freq/random_mean_total_return"]) for g in got])
                r_o = out.setdefault(f"random_{key}", {})
                r_o[f"sharpe_c{cost}"] = {"point": rs["mean"], "lo": rs["lo"], "hi": rs["hi"]}
                r_o[f"pnl_block_c{cost}"] = {"mean": rp["mean"], "lo": rp["lo"], "hi": rp["hi"]}
            ctl = [per.get((cid, "control", f)) for f in F]
            arm_rows = [per.get((cid, arm, f)) for f in F]
            if all(g is not None for g in ctl):
                for f, a_row, c_row in zip(F, arm_rows, ctl):
                    if a_row is not None and abs(float(a_row["buy_and_hold/total_return"]) -
                                                 float(c_row["buy_and_hold/total_return"])) > 1e-9:
                        fail(f"material: buy-and-hold differs between {arm} and control on fold {f}")
                sh = tci([float(g["buy_and_hold/sharpe_net"]) for g in ctl])
                pl = tci([float(g["buy_and_hold/total_return"]) for g in ctl])
                bh = out.setdefault(f"BH_{arm}", {})
                bh[f"sharpe_c{cost}"] = {"point": sh["mean"], "lo": sh["lo"], "hi": sh["hi"],
                                         "per_fold": [float(g["buy_and_hold/sharpe_net"]) for g in ctl]}
                bh[f"pnl_block_c{cost}"] = {"mean": pl["mean"], "lo": pl["lo"], "hi": pl["hi"],
                                            "per_fold": [float(g["buy_and_hold/total_return"]) for g in ctl]}
            if cost == 0 and all(g is not None for g in ctl) and all(g is not None for g in arm_rows):
                out[f"{arm}_minus_control_sharpe_c0"] = tci([float(a["sharpe_net"]) - float(c["sharpe_net"])
                                                             for a, c in zip(arm_rows, ctl)])
    return out, Path(new[-1]).parent.name


def cost(cells):
    """Launch walls and machine records from cells_wall.tsv and machine_log.tsv (SPEC "The output": the cost)."""
    tsv = HERE / "cells_wall.tsv"
    if not tsv.exists():
        return None
    rs = list(csv.DictReader(open(tsv, encoding="utf-8"), delimiter="\t"))
    used = sum(float(r["wall_s"]) for r in rs)
    out = {"gpu_time_s": used, "gpu_time_min": used / 60, "cap_min": 180, "cell_wall_sum_s": used,
           "two_slot_gain": 1.0, "slots": 1, "launches": len(rs),
           "failed_launches": [{k: r[k] for k in ("slot", "arm", "fold", "status", "kind", "wall_s", "error")}
                               for r in rs if r["status"] != "done"], "per_arm": {}}
    for arm in ("control",) + ARMS:
        done = [r for r in rs if r["arm"] == arm and r["status"] == "done"]
        if not done:
            continue
        walls = [float(r["wall_s"]) for r in done]
        peaks = [float(r["commit_gb_peak"]) for r in done if r["commit_gb_peak"]]
        before = [float(r["commit_gb_before"]) for r in done if r["commit_gb_before"]]
        rise = [float(r["commit_gb_peak"]) - float(r["commit_gb_before"]) for r in done
                if r["commit_gb_peak"] and r["commit_gb_before"]]
        eps = [cells[arm][int(r["fold"])]["epoch_s_med"] for r in done if int(r["fold"]) in cells[arm]]
        out["per_arm"][arm] = {"cells": len(done), "wall_s_median": statistics.median(walls),
                               "wall_s_sum": sum(walls), "epoch_s_median": statistics.median(eps) if eps else None,
                               "commit_gb_before_median": statistics.median(before) if before else None,
                               "commit_gb_peak_max": max(peaks) if peaks else None,
                               "commit_rise_gb_median": statistics.median(rise) if rise else None,
                               "pcie": sorted({f"gen{r['pcie_gen']} x{r['pcie_width']}" for r in done})}
    mpath = HERE / "machine_log.tsv"
    if mpath.exists():
        ms = list(csv.DictReader(open(mpath, encoding="utf-8"), delimiter="\t"))
        cg = [float(m["commit_gb"]) for m in ms if m.get("commit_gb")]
        cf = [float(m["c_free_gb"]) for m in ms if m.get("c_free_gb")]
        fb = [float(m["fb_mb"]) for m in ms if m.get("fb_mb")]
        out["machine"] = {"rows": len(ms), "commit_gb_max": max(cg) if cg else None,
                          "c_free_gb_min": min(cf) if cf else None, "fb_mb_max": max(fb) if fb else None,
                          "pcie": sorted({f"gen{m['pcie_gen']} x{m['pcie_width']}" for m in ms if m.get("pcie_gen")})}
    return out


def main():
    pc_path = HERE / "preflight_check.json"
    pc = json.load(open(pc_path, encoding="utf-8")) if pc_path.exists() else {}
    exempt = {a for a, d in (pc.get("decisions") or {}).items() if str(d).startswith("overfit_exception")}
    cells, failed = load_cells()
    checks = check_all(cells, exempt)
    spe_seen = {a: sorted({v["steps_per_epoch"] for v in per.values()}, key=lambda x: (x is None, x or 0))
                for a, per in cells.items()}
    checks["steps_per_epoch_measured"] = spe_seen
    # arms with no cell (train60 when the tail does not run) have nothing to check
    checks["steps_per_epoch_equals_spec"] = all(seen == [STEPS_OF[a]] for a, seen in spe_seen.items() if seen)
    add_yardstick(cells)
    coll = collapse(cells, failed)
    rules = {arm: outcome(cells, arm, coll) for arm in ARMS}
    s_seed = float(json.load(open(S2 / "power_inputs.json", encoding="utf-8"))["seed_sd"]["hygiene"]["crpss"])
    power = {arm: stage3_power(r["d"]["mean"], r["d"]["sd"], s_seed) for arm, r in rules.items()
             if r.get("outcome") == "pass"}
    passing = sorted((a for a in ARMS if rules[a].get("outcome") == "pass"), key=lambda a: -rules[a]["d"]["mean"])
    card_arm = passing[0] if passing else "train90"
    card_verdict = {"pass": "lead", "reversed": "reversed", "stopped": "stopped"}.get(rules[card_arm].get("outcome"),
                                                                                     "stopped")
    dose = None
    if rules["train60"]["n"] >= MIN_FOLDS:
        common = [f for f in rules["train90"]["folds"] if f in rules["train60"]["folds"]]
        dd = [cells["train90"][f]["crpss_c"] - cells["train60"][f]["crpss_c"] for f in common]
        dose = tci(dd)
        dose.update({"folds": common, "diffs": dd})
    sec = secondaries(cells, rules)
    lev = levels(cells, rules)
    mat, mat_src = material(cells, rules)
    cst = cost(cells)

    def strip(v):
        return {k: x for k, x in v.items() if k not in ("blocks",)}

    res = {"study": "nt417_overfit_s2", "spec": "SPEC.md (b776b820, committed alone)", "folds": list(FOLDS),
           "checks": checks, "preflight_exempt": sorted(exempt), "failed_cells": failed,
           "cells": {a: {str(f): strip(v) for f, v in per.items()} for a, per in cells.items()},
           "collapse": coll, "rules": rules, "card_arm": card_arm, "card_verdict": card_verdict,
           "stage3_power": power, "dose_d90_minus_d60": dose, "levels": lev, "secondary": sec,
           "material": mat, "material_source": mat_src, "cost": cst,
           "thresholds": {"delta": DELTA, "dir_guard": GUARD, "collapse_sigma_dispersion": COLLAPSE_DISP,
                          "min_folds": MIN_FOLDS, "seed_sd": s_seed}}
    json.dump(res, open(HERE / "results.json", "w", encoding="utf-8"), indent=1, default=float)
    L = [f"# nt417_overfit_s2; checks {checks}; preflight exempt {sorted(exempt)}", ""]
    for arm in ARMS:
        r = rules[arm]
        L.append(f"## {arm}: folds {r['folds']} -> {r['label']}")
        if "d" in r:
            x, g = r["d"], r["g"]
            L.append(f"  d (crpss_c) {x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] sd {x['sd']:.4f} pos "
                     f"{x['pos']}/{x['n']} | g (dir) {g['mean']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}] | gain "
                     f"{r['gain']} guard {r['guard_holds']} no-collapse {r['no_collapse']} {r['collapse']}")
            L.append("  per fold d: " + ", ".join(f"f{f} {v:+.4f}" for f, v in zip(r["folds"], x["diffs"])))
        for who in (arm, "control"):
            s = sec.get(f"{who}@{arm}_folds")
            if s:
                L.append(f"  {who:8s} served {s['served']['per_fold']} steps {s['served_steps']['per_fold']} ran "
                         f"{s['ran']['per_fold']} (epoch-1 serves {s['served_e1_count']}, censored "
                         f"{s['censored_folds']}); fit val served/e1 {s['fit_val_served_over_e1']['median']:.3f}, "
                         f"stop/served {s['fit_val_stop_over_served']['median']:.3f}")
        if arm in lev:
            lv = lev[arm]
            L.append(f"  levels (crpss_c): arm {lv['arm']['mean']:+.4f}, control {lv['control']['mean']:+.4f}, "
                     f"rv_gauss {lv['rv_gauss']['mean']:+.4f}, HAR {lv['har']['mean']:+.4f}; share of control's gap to "
                     f"HAR closed {lv['share_of_gap_closed']:+.2f}")
        if f"yardstick_{arm}" in sec:
            y = sec[f"yardstick_{arm}"]["shift_stored_minus_c"]
            L.append(f"  yardstick: stored crpss - crpss_c {y['mean']:+.4f} [{y['lo']:+.4f}, {y['hi']:+.4f}]")
        L.append("")
    L.append(f"card: {card_arm} -> {card_verdict}; stage-3 power {json.dumps(power)}")
    if dose:
        L.append(f"dose d90 - d60: {dose['mean']:+.4f} [{dose['lo']:+.4f}, {dose['hi']:+.4f}] on {dose['folds']}")
    if mat:
        L.append(f"material line ({mat_src}); c0 reproduces the stored backtests to "
                 f"{mat['check_c0_reproduces_stored_backtest_max_abs_diff']:.3g}")
        for key, o in mat.items():
            if not isinstance(o, dict) or "sharpe_c0" not in o:
                continue
            for c in (0, 10):
                s, p = o.get(f"sharpe_c{c}"), o.get(f"pnl_block_c{c}")
                if s and p:
                    tr = o.get(f"trades_block_c{c}")
                    L.append(f"  {key:22s} {c:2d} bps net Sharpe {s['point']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] "
                             f"P&L/block {100 * p['mean']:+.2f}%" + (f" trades {tr:.0f}" if tr is not None else ""))
    if cst:
        L.append(f"cost: GPU time {cst['gpu_time_min']:.1f} of 180 summed cell-minutes, {cst['launches']} launches, "
                 f"failed {len(cst['failed_launches'])}; per arm " + json.dumps(
                     {a: {k: (round(v, 1) if isinstance(v, float) else v) for k, v in p.items()}
                      for a, p in cst["per_arm"].items()}))
    (HERE / "tables.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
