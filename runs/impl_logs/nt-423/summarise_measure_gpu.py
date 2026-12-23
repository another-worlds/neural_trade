"""NT-423 criterion 1: summarise the GPU measurement of the screen's output checks from the screen rows themselves.

``measure_output_checks.py`` writes its JSON only after every repeat. The GPU run of 2026-12-23 was stopped after its
first repeat (the trials took 3-4x the brief's estimate, see measure_gpu.md), so this script reads the four arms' rows
(``<store>/r<rep>/screens/example_6h_nt423_<arm>_r<rep>/results.jsonl``), computes the same per-arm summary as
``measure_output_checks.py`` (``summary()``: wall, checks, score) plus the paired per-trial differences, and adds the
machine's state sampled during the run (``smi_during.csv``: PCIe link, P-state, GPU utilisation; ``cpu_during_wmi.csv``:
system CPU load).

Usage: python summarise_measure_gpu.py --store <scratch store> --scratch <dir with the samples> --out measure_gpu.json
       python summarise_measure_gpu.py --rows-dir measure_gpu_logs/rows --scratch measure_gpu_logs --out measure_gpu.json
       (the second form rebuilds the JSON from the committed copies; it gives the same numbers)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics

ap = argparse.ArgumentParser()
ap.add_argument("--store", default="", help="the measurement's scratch store (or --rows-dir)")
ap.add_argument("--rows-dir", default="", help="committed copies of the rows: <dir>/<arm>_r<rep>.jsonl")
ap.add_argument("--scratch", required=True, help="the folder with smi_during.csv and cpu_during_wmi.csv")
ap.add_argument("--out", required=True)
ap.add_argument("--git", default="")
a = ap.parse_args()

ARMS = ("fresh_on", "fresh_off", "grouped_on", "grouped_off")


def rows_of(arm):
    out = []
    if a.rows_dir:   # the committed copies: <rows_dir>/<arm>_r<rep>.jsonl
        files = sorted(glob.glob(os.path.join(a.rows_dir, f"{arm}_r*.jsonl")))
        reps = [int(os.path.basename(f)[len(arm) + 2:-6]) for f in files]
    else:
        files = sorted(glob.glob(os.path.join(a.store, "r*", "screens", f"example_6h_nt423_{arm}_r*", "results.jsonl")))
        reps = [int(f.replace("\\", "/").split("/screens/")[0].rsplit("/r", 1)[-1]) for f in files]
    for f, rep in zip(files, reps):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            r["_rep"] = rep
            out.append(r)
    return sorted(out, key=lambda r: (r["_rep"], r["trial_index"]))


def fmean(xs):
    return statistics.fmean(xs) if xs else None


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else None


def summary(rows):   # the same fields as measure_output_checks.py's summary()
    walls = [float(r["wall_s"]) for r in rows]
    checks = [float(((r.get("health") or {}).get("output_checks") or {}).get("seconds") or 0.0) for r in rows]
    scores = [float((r.get("timings") or {}).get("score_s") or 0.0) for r in rows]
    skipped = sum(1 for r in rows if ((r.get("health") or {}).get("output_checks") or {}).get("skipped"))
    t = lambda k: [float((r.get("timings") or {}).get(k) or 0.0) for r in rows]   # noqa: E731
    return {"n": len(rows), "reps": sorted({r["_rep"] for r in rows}), "trial_index": [r["trial_index"] for r in rows],
            "wall_mean": fmean(walls), "wall_median": statistics.median(walls) if walls else None, "wall_sd": sd(walls),
            "checks_mean": fmean(checks), "checks_sd": sd(checks), "score_mean": fmean(scores), "n_skipped": skipped,
            "walls": walls, "checks": checks, "scores": scores, "train_s": t("train_s"), "build_s": t("build_s"),
            "load_s": t("load_s"), "prep_s": t("prep_s"),
            "epoch_s": [list((r.get("timings") or {}).get("epoch_s") or []) for r in rows],
            "clipped_share": [((r.get("health") or {}).get("clipped_share")) for r in rows],
            "passed": [r.get("passed") for r in rows], "reasons": [r.get("reasons") for r in rows]}


res = {"git": a.git, "store": a.store or None, "rows_dir": a.rows_dir or None, "arms": {}}
for arm in ARMS:
    res["arms"][arm] = summary(rows_of(arm))

for path in ("fresh", "grouped"):
    on, off = res["arms"][f"{path}_on"], res["arms"][f"{path}_off"]
    if not on["n"] or not off["n"]:
        continue
    cost = on["wall_mean"] - off["wall_mean"]
    res[f"{path}_cost_s"], res[f"{path}_cost_share"] = cost, cost / off["wall_mean"]
    # paired by (rep, trial index): the same trial with and without the checks
    pairs = {}
    for side, rows in (("on", rows_of(f"{path}_on")), ("off", rows_of(f"{path}_off"))):
        for r in rows:
            pairs.setdefault((r["_rep"], r["trial_index"]), {})[side] = r
    diffs = [(k, p["on"]["wall_s"] - p["off"]["wall_s"], p["off"]["wall_s"]) for k, p in sorted(pairs.items())
             if "on" in p and "off" in p]
    res[f"{path}_paired"] = [{"rep": k[0], "trial_index": k[1], "wall_on_minus_off_s": d, "wall_off_s": w}
                             for k, d, w in diffs]
    # the checks' own seconds against the trial without them: the direct reading (checks_s is timed inside the trial)
    res[f"{path}_checks_share_of_off_wall"] = on["checks_mean"] / off["wall_mean"]
    res[f"{path}_checks_share_of_on_wall_minus_checks"] = on["checks_mean"] / (on["wall_mean"] - on["checks_mean"])

# fresh path without the process's first trial (TF/GPU initialisation and the first trace land in it)
fon = [r for r in rows_of("fresh_on") if not (r["_rep"] == 0 and r["trial_index"] == 0)]
foff = [r for r in rows_of("fresh_off") if not (r["_rep"] == 0 and r["trial_index"] == 0)]
if fon and foff:
    won, woff = fmean([r["wall_s"] for r in fon]), fmean([r["wall_s"] for r in foff])
    chk = fmean([((r["health"].get("output_checks") or {}).get("seconds") or 0.0) for r in fon])
    res["fresh_excluding_trial0"] = {"n_on": len(fon), "n_off": len(foff), "wall_on_mean": won, "wall_off_mean": woff,
                                     "cost_s": won - woff, "cost_share": (won - woff) / woff, "checks_mean": chk,
                                     "checks_share_of_off_wall": chk / woff}
# grouped path: score_s by position in the group (the first trial builds and traces the probe)
for arm in ("grouped_on", "grouped_off"):
    res[f"{arm}_score_by_trial"] = [(r["_rep"], r["trial_index"], r["timings"]["score_s"]) for r in rows_of(arm)]

# the machine during the run
smi = os.path.join(a.scratch, "smi_during.csv")
if os.path.exists(smi):
    rows = [r for r in csv.reader(open(smi, encoding="utf-8", errors="replace")) if r and r[0][:4].isdigit()]
    loaded = [r for r in rows if r[5].strip() in ("P0", "P1", "P2", "P3", "P4")]
    res["gpu_samples"] = {"n": len(rows), "n_loaded_P0_P4": len(loaded),
                          "link_loaded": sorted({f"gen {r[1].strip()} x{r[2].strip()} (max gen {r[3].strip()} x{r[4].strip()})"
                                                 for r in loaded}),
                          "util_pct_loaded_median": statistics.median([float(r[7].strip().rstrip(' %')) for r in loaded])
                          if loaded else None,
                          "util_pct_all_median": statistics.median([float(r[7].strip().rstrip(' %')) for r in rows])
                          if rows else None,
                          "first": rows[0][0] if rows else None, "last": rows[-1][0] if rows else None}
cpu = os.path.join(a.scratch, "cpu_during_wmi.csv")
if os.path.exists(cpu):
    vals = []
    for line in open(cpu, encoding="utf-8-sig"):
        parts = line.strip().split(",")
        if len(parts) == 2 and parts[1].replace(".", "").isdigit():
            vals.append(float(parts[1]))
    res["cpu_load_samples"] = {"n": len(vals), "min": min(vals) if vals else None,
                               "median": statistics.median(vals) if vals else None, "max": max(vals) if vals else None,
                               "note": "system CPU load (Win32_Processor.LoadPercentage) every ~10 s while the lock was held; "
                                       "the measurement's own process is the main load (other agents waited on the lock)"}
json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
for arm in ARMS:
    s = res["arms"][arm]
    if s["n"]:
        print(f"{arm:<12} n {s['n']}  wall mean {s['wall_mean']:.2f} (sd {s['wall_sd'] or 0:.2f}) median {s['wall_median']:.2f}"
              f"  checks mean {s['checks_mean']:.3f} (sd {s['checks_sd'] or 0:.3f})  score mean {s['score_mean']:.3f}"
              f"  train_s {[round(x, 1) for x in s['train_s']]}  checks {[round(x, 2) for x in s['checks']]}")
for path in ("fresh", "grouped"):
    if f"{path}_cost_s" in res:
        print(f"{path}: wall(on) - wall(off) {res[f'{path}_cost_s']:+.2f} s = {res[f'{path}_cost_share']:+.1%} of wall(off);"
              f" checks' own seconds / wall(off) {res[f'{path}_checks_share_of_off_wall']:.1%};"
              f" paired diffs {[round(p['wall_on_minus_off_s'], 1) for p in res[f'{path}_paired']]}")
if "fresh_excluding_trial0" in res:
    e = res["fresh_excluding_trial0"]
    print(f"fresh without the process's first trial: cost {e['cost_s']:+.2f} s = {e['cost_share']:+.1%};"
          f" checks / wall(off) {e['checks_share_of_off_wall']:.1%}")
print("gpu", res.get("gpu_samples"))
print("cpu", res.get("cpu_load_samples"))
print("written", a.out)
