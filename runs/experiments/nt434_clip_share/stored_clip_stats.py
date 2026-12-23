"""NT-434 (exploratory), part 1: the clip statistics already stored by real trainings (read only, no training).

For notebook 01's newest run and every scenario cell under ``<main checkout>/runs/scenarios`` with a
``training_log.csv``: per epoch, the share of training steps on which each clip group's PRE-clip norm exceeded
``GRAD_CLIP_NORM`` (``grad_clip_steps_main`` / ``grad_clip_steps_indicator``, counted by ``train_step`` on EVERY
step, NT-037, divided by the epoch's steps = ceil(n_train / BATCH_SIZE)), each group's epoch-maximum pre-clip norm
(``grad_norm_max_*``) and the epoch mean of the combined norm on the logged steps (``grad_global_norm``, the value the
screen's ``clipped_share`` thresholds). Cells whose log has no ``grad_clip_steps_main`` (before NT-037) are listed as
such. Each cell is labelled by layout (``FOLD_LAYOUT``, data file), batch size, LR, the hygiene bundle (D-073) and its
scenario's ``run.calibrate``.

Cells with an injected defect are kept in ``runs`` (``injected_defect: true``) and left out of ``summary``: the
scenarios in ``INJECTED_SCENARIOS`` (NT-356's and NT-421's positive controls: LAMBDA_NLL_OUTER x1000,
LAMBDA_DIR_OUTER x0.001) and any cell whose LAMBDA_NLL_OUTER or LAMBDA_DIR_OUTER is not 1.

Usage: python stored_clip_stats.py --runs <main checkout>/runs --out stored_clip_stats.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import statistics

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--nb01", default="20261202T223511Z-0d2047cd-dirty-09778eb4", help="notebook 01's newest run dir")
ap.add_argument("--out", required=True)
a = ap.parse_args()

KEYS = ("GRAD_CLIP_NORM", "LR", "BATCH_SIZE", "INDICATOR_LR_MULT", "FOLD_LAYOUT", "CSV_PATH", "TRAIN_METRICS_EVERY",
        "VARIANCE_CONTEXT", "TRUNK_INPUT_NORM", "DIRECTION_SKIP_INIT", "DIRECTION_SKIP_STANDARDIZE",
        "DIRECTION_DEEP_ZERO_INIT", "LAMBDA_EXTENDED_TREND", "INPUT_SERIES", "MODEL_NAME", "DETERMINISTIC_GRU",
        "PROBE_GRADIENTS", "MAX_SEQUENCE_COUNT", "EPOCHS", "LAMBDA_NLL_OUTER", "LAMBDA_DIR_OUTER")
# Scenarios whose cells inject a defect on purpose (their specs' descriptions): not healthy training, so not summarised.
INJECTED_SCENARIOS = ("monitor_v5_inject", "monitor_v6_pc")


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def scenario_calibrate(cell_dir):
    specs = sorted(glob.glob(os.path.join(os.path.dirname(cell_dir.rstrip("/\\")), "specs", "*.json")))
    for sp in specs:
        try:
            run = (json.load(open(sp, encoding="utf-8")).get("run") or {})
            if "calibrate" in run:
                return bool(run["calibrate"])
        except Exception:
            continue
    return None


def one(cell_dir, kind):
    cfg_path, log_path, meta_path = (os.path.join(cell_dir, n) for n in ("config.yaml", "training_log.csv", "meta.json"))
    if not (os.path.exists(cfg_path) and os.path.exists(log_path) and os.path.exists(meta_path)):
        return None
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8")) or {}
    meta = json.load(open(meta_path, encoding="utf-8"))
    n_train = ((meta.get("blocks") or {}).get("train") or {}).get("n")
    rows = list(csv.DictReader(open(log_path, encoding="utf-8")))
    sel = {k: cfg.get(k) for k in KEYS}
    csvp = str(sel.get("CSV_PATH") or "")
    layout = ("binance_timed" if "nt_fwd_data" in csvp and sel.get("FOLD_LAYOUT") == "timed" else
              "reference_30d" if csvp.endswith("binance_btcusdt_1min_ccxt.csv") else
              "long_file" if "Bitcoin_BTCUSDT" in csvp else f"other({sel.get('FOLD_LAYOUT')})")
    hygiene = (sel.get("VARIANCE_CONTEXT") is True and sel.get("TRUNK_INPUT_NORM") == "standardize"
               and sel.get("DIRECTION_SKIP_INIT") == "logistic")
    bs = int(sel.get("BATCH_SIZE") or 0)
    steps = math.ceil(n_train / bs) if (n_train and bs) else None
    steps_src = "meta.blocks.train.n / BATCH_SIZE" if steps else None
    sj = os.path.join(cell_dir, "steps.jsonl")
    if steps is None and os.path.exists(sj):   # a train_and_evaluate run (notebook 01): step = epoch * S + batch
        for line in open(sj, encoding="utf-8"):
            rec = json.loads(line)
            if rec.get("epoch", 0) >= 1:
                steps = (int(rec["step"]) - int(rec["batch"])) // int(rec["epoch"])
                steps_src = "steps.jsonl: (step - batch) / epoch"
                break
    has = bool(rows) and "grad_clip_steps_main" in rows[0]
    ep = []
    for r in rows:
        e = {"epoch": int(float(r.get("epoch", len(ep)))), "grad_global_norm_mean_logged": fnum(r.get("grad_global_norm")),
             "lr_used": fnum(r.get("lr_used")), "lr_indicator_used": fnum(r.get("lr_indicator_used")),
             "loss": fnum(r.get("loss"))}
        if has:
            cm, ci = fnum(r.get("grad_clip_steps_main")), fnum(r.get("grad_clip_steps_indicator"))
            e.update({"clip_steps_main": cm, "clip_steps_indicator": ci,
                      "norm_max_main": fnum(r.get("grad_norm_max_main")),
                      "norm_max_indicator": fnum(r.get("grad_norm_max_indicator")),
                      "clip_share_main": (cm / steps) if (cm is not None and steps) else None,
                      "clip_share_indicator": (ci / steps) if (ci is not None and steps) else None})
        ep.append(e)
    rel = cell_dir.replace("\\", "/").split("/runs/", 1)[-1]
    scenario = rel.split("/")[1] if kind == "scenario_cell" else "notebook01"
    injected = (scenario in INJECTED_SCENARIOS
                or any(fnum(sel.get(k)) not in (None, 1.0) for k in ("LAMBDA_NLL_OUTER", "LAMBDA_DIR_OUTER")))
    return {"kind": kind, "dir": rel, "scenario": scenario, "injected_defect": injected, "layout": layout,
            "hygiene_bundle": hygiene, "calibrate": scenario_calibrate(cell_dir) if kind == "scenario_cell" else True,
            "n_train": n_train, "steps_per_epoch": steps, "steps_per_epoch_source": steps_src, "has_group_counters": has, "config": sel, "epochs": ep}


out = []
nb = os.path.join(a.runs, a.nb01)
r = one(nb, "notebook01")
if r:
    out.append(r)
for cell in sorted(glob.glob(os.path.join(a.runs, "scenarios", "*", "*"))):
    if os.path.isdir(cell) and os.path.basename(cell) != "specs":
        r = one(cell, "scenario_cell")
        if r:
            out.append(r)

# summary per (layout, hygiene, batch, LR, calibrate): epoch-pooled clip shares of the cells with counters
groups = {}
for r in out:
    if not r["has_group_counters"] or r["injected_defect"]:
        continue
    c = r["config"]
    key = (r["layout"], r["hygiene_bundle"], c.get("BATCH_SIZE"), c.get("LR"), r["calibrate"], c.get("GRAD_CLIP_NORM"))
    g = groups.setdefault(key, {"cells": 0, "share_main": [], "share_ind": [], "share_main_ep0": [], "share_main_later": [],
                                "max_main": [], "max_ind": [], "gnorm_mean": [], "scen": set()})
    g["cells"] += 1
    g["scen"].add(r["dir"].split("/")[1] if r["kind"] == "scenario_cell" else "notebook01")
    for e in r["epochs"]:
        if e.get("clip_share_main") is not None:
            g["share_main"].append(e["clip_share_main"])
            (g["share_main_ep0"] if e["epoch"] == 0 else g["share_main_later"]).append(e["clip_share_main"])
        if e.get("clip_share_indicator") is not None:
            g["share_ind"].append(e["clip_share_indicator"])
        for k_src, k_dst in (("norm_max_main", "max_main"), ("norm_max_indicator", "max_ind"),
                             ("grad_global_norm_mean_logged", "gnorm_mean")):
            if e.get(k_src) is not None:
                g[k_dst].append(e[k_src])


def q(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))]


summary = []
for key, g in sorted(groups.items(), key=lambda kv: str(kv[0])):
    summary.append({"layout": key[0], "hygiene_bundle": key[1], "batch_size": key[2], "lr": key[3], "calibrate": key[4],
                    "clip": key[5], "cells": g["cells"], "scenarios": sorted(g["scen"]), "cell_epochs": len(g["share_main"]),
                    "clip_share_main_mean": statistics.fmean(g["share_main"]) if g["share_main"] else None,
                    "clip_share_main_epoch0_mean": statistics.fmean(g["share_main_ep0"]) if g["share_main_ep0"] else None,
                    "clip_share_main_later_mean": statistics.fmean(g["share_main_later"]) if g["share_main_later"] else None,
                    "clip_share_indicator_mean": statistics.fmean(g["share_ind"]) if g["share_ind"] else None,
                    "norm_max_main_median": q(g["max_main"], 0.5), "norm_max_main_max": max(g["max_main"]) if g["max_main"] else None,
                    "norm_max_indicator_median": q(g["max_ind"], 0.5),
                    "norm_max_indicator_max": max(g["max_ind"]) if g["max_ind"] else None,
                    "combined_epoch_mean_median": q(g["gnorm_mean"], 0.5),
                    "combined_epoch_mean_p10": q(g["gnorm_mean"], 0.1), "combined_epoch_mean_p90": q(g["gnorm_mean"], 0.9),
                    "epochs_with_main_clip": (sum(1 for x in g["share_main"] if x > 0) / len(g["share_main"]))
                    if g["share_main"] else None,
                    "epochs_with_indicator_clip": (sum(1 for x in g["share_ind"] if x > 0) / len(g["share_ind"]))
                    if g["share_ind"] else None,
                    "norm_max_main_p90": q(g["max_main"], 0.9), "norm_max_indicator_p90": q(g["max_ind"], 0.9),
                    "clip_share_main_p90": q(g["share_main"], 0.9), "clip_share_indicator_p90": q(g["share_ind"], 0.9)})

n_inj = sum(1 for r in out if r["has_group_counters"] and r["injected_defect"])
json.dump({"source_runs": a.runs, "n_runs": len(out), "n_with_counters": sum(r["has_group_counters"] for r in out),
           "n_injected_excluded": n_inj, "injected_scenarios": list(INJECTED_SCENARIOS),
           "summary": summary, "runs": out}, open(a.out, "w", encoding="utf-8"), separators=(",", ":"))
print(f"runs read {len(out)}, with per-group clip counters {sum(r['has_group_counters'] for r in out)}, "
      f"of which {n_inj} with an injected defect, left out of the summary")
for s in summary:
    print(f"{s['layout']:<14} hyg {str(s['hygiene_bundle']):<5} bs {s['batch_size']:<5} lr {s['lr']} cal {s['calibrate']} "
          f"cells {s['cells']:>3} ep {s['cell_epochs']:>4} | clip share main {s['clip_share_main_mean']:.3f} "
          f"(ep0 {s['clip_share_main_epoch0_mean'] if s['clip_share_main_epoch0_mean'] is None else round(s['clip_share_main_epoch0_mean'], 3)}, "
          f"later {s['clip_share_main_later_mean'] if s['clip_share_main_later_mean'] is None else round(s['clip_share_main_later_mean'], 3)}) "
          f"ind {s['clip_share_indicator_mean']:.3f} | max main med {s['norm_max_main_median']:.1f} "
          f"ind med {s['norm_max_indicator_median']:.1f} | combined epoch mean med {s['combined_epoch_mean_median']}"
          f" [{s['scenarios'][:3]}]")
