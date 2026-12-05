"""nt408_arm_lr_s2 driver (SPEC "Folds", "GPU budget and stop rule"): one GPU cell at a time, fold by fold.

For each fold in the scenario's order, while the budget rule allows: launches of
`neural-trade scenario run fold_specs/fold<f>.yaml --store <worktree>/runs --max-cells 1`, one cell each (the engine
takes the fold's next unfinished cell, in the variants' order: control_lr5e4, control_lr2p5e4, window_sigma_lr5e4,
window_sigma_lr2p5e4).

Before every launch (SPEC; nt408_machine.wait_gpu_gate): the GPU is free (nvidia-smi dmon, 10 samples: median sm <= 30%,
max fb <= 2000 MB), the Windows commit charge is under 45 GB, C: has at least 10 GB free, and no pytest run with -n is on
the machine; otherwise it waits 60 s and checks again. A failed check counts as busy; the waits are not GPU time. The
CPU load before each launch is recorded. While a launch runs, C: is watched every 15 s: below 5 GB free the launch's
process tree is killed, its wall is recorded as GPU time, and the driver stops (exit 4; the lead's machine rule, RUNBOOK
"Traps on this machine").

Budget (SPEC): GPU time is the sum of every launch's wall, failed launches included. Cap 9,000 s (150 minutes).
- Before each fold, with m the median GPU time of the closed folds (2,040 s before the first): the fold starts only if
  used + m <= 9,000 s. With --allow-fifth-fold (the lead's decision on the GPU-time record, SPEC), the 5th fold may
  start while used + m <= 10,800 s; no later fold starts past 9,000 s.
- A started fold runs to its end, but no launch starts if used + its projection > 10,800 s (the item's 3-hour cap).
  The projection is the median wall of the done cells of its variant, or 600 s before the first.
- If the driver ends with fewer than 5 closed folds, the screen is incomplete (exit 3) and nothing is analysed.

Failures (SPEC): a launch whose cell failed in the machine (MemoryError and the other infrastructure signatures) or that
left no result.json is re-run once (`--retry-failed` for a failed cell); both launches count. A preflight block or a
hard monitor alarm is a finding: recorded, not re-run (the engine then skips that cell). Two unexplained failures in a
row stop the driver (exit 2) for the experimenter.

Resumable: it re-reads cells_wall.tsv. Writes cells_wall.tsv and driver_log.txt next to this file, each launch's console
to logs/fold<f>.log, and a lock file logs/GPU_JOB.lock while it runs (logs/ is git-ignored).
Run (Git Bash, from anywhere): PYTHONIOENCODING=utf-8 python driver.py [--allow-fifth-fold]
"""
import argparse
import csv
import glob
import json
import os
import statistics
import sys
from datetime import datetime
from pathlib import Path

import yaml

from nt408_machine import KILLED, cpu_load, run_watched, wait_gpu_gate

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
PY = "C:/Users/Step/miniforge3/envs/nt/python"
STORE = WT / "runs"
CELLS = STORE / "scenarios" / "nt408_arm_lr_s2"
SPEC_YAML = yaml.safe_load((WT / "configs/scenarios/nt408_arm_lr_s2.yaml").read_text(encoding="utf-8"))
FOLDS = SPEC_YAML["folds"]
VARIANTS = tuple(SPEC_YAML["variants"])
TSV = HERE / "cells_wall.tsv"
LOG = HERE / "driver_log.txt"
LOGS = HERE / "logs"
LOCK = LOGS / "GPU_JOB.lock"
CAP_S, HARD_S = 9000.0, 10800.0
M0_FOLD_S, M0_CELL_S = 2040.0, 600.0
MIN_FOLDS = 5
COLS = ["slot", "fold", "variant", "cell_dir", "start_local", "end_local", "wall_s", "exit", "status", "retry_of",
        "cpu_load_before", "commit_gb_before", "c_free_gb_before", "sm_before", "fb_before", "error"]
INFRA = ("MemoryError", "ResourceExhaustedError", "_ArrayMemoryError", "paging file", "Файл подкачки",
         "3221225477", "3221225725", "infrastructure_error", "OOM", "CUDA_ERROR_OUT_OF_MEMORY")


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def rows():
    if not TSV.exists():
        return []
    with open(TSV, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def append(row):
    new = not TSV.exists()
    with open(TSV, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t", lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in COLS})


def results(fold):
    return {p: json.load(open(p, encoding="utf-8")) for p in
            glob.glob(str(CELLS / f"*__f{fold}__s0-*" / "result.json"))}


def variant_of(name):
    for v in VARIANTS:
        if f"-{v}__f" in name:
            return v
    return ""


def is_infra(r):
    txt = json.dumps(r.get("error") or "") + json.dumps(r.get("report") or "")
    return any(s in txt for s in INFRA)


def closed_variants(fold):
    """Variants with a result: done, or failed with a finding that is not the machine's (not re-run)."""
    out = set()
    for p, r in results(fold).items():
        v = variant_of(Path(p).parent.name)
        if v and (r.get("status") == "done" or not is_infra(r)):
            out.add(v)
    return out


def fold_closed(fold):
    return closed_variants(fold) == set(VARIANTS)


def budget():
    rs = rows()
    used = sum(float(r["wall_s"]) for r in rs)
    closed = [f for f in FOLDS if fold_closed(f)]
    times = [sum(float(r["wall_s"]) for r in rs if int(r["fold"]) == f) for f in closed]
    m = statistics.median(times) if times else M0_FOLD_S
    return used, m, len(closed)


def projection(variant):
    walls = [float(r["wall_s"]) for r in rows() if r["status"] == "done" and r["variant"] == variant]
    return statistics.median(walls) if walls else M0_CELL_S


def launch(fold, retry_of=""):
    rec = wait_gpu_gate(log)
    load = cpu_load()
    before = set(results(fold))
    slot = len(rows()) + 1
    LOGS.mkdir(exist_ok=True)
    cmd = [PY, "-m", "neural_trade.cli", "scenario", "run", str(HERE / "fold_specs" / f"fold{fold}.yaml"),
           "--store", str(STORE), "--max-cells", "1"]
    if retry_of:
        cmd.append("--retry-failed")
    env = dict(os.environ, PYTHONPATH=str(WT / "src"), PYTHONIOENCODING="utf-8")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    start = datetime.now().isoformat(timespec="seconds")
    log(f"slot {slot}: fold {fold} launching (retry_of={retry_of or '-'}) cpu {load} {rec}")
    code, wall = run_watched(cmd, cwd=WT, env=env, log_path=LOGS / f"fold{fold}.log", timeout=3600, log=log)
    new = sorted(set(results(fold)) - before)
    if code == KILLED:
        status, cell, err = KILLED, ";".join(Path(p).parent.name for p in new), "C: below 5 GB free"
    elif len(new) == 1:
        r = results(fold)[new[0]]
        status, cell, err = r.get("status"), Path(new[0]).parent.name, json.dumps(r.get("error"))[:300]
    else:
        status, cell, err = ("no_result" if not new else "several"), ";".join(Path(p).parent.name for p in new), ""
    row = {"slot": slot, "fold": fold, "variant": variant_of(cell), "cell_dir": cell, "start_local": start,
           "end_local": datetime.now().isoformat(timespec="seconds"), "wall_s": wall, "exit": code,
           "status": status, "retry_of": retry_of, "cpu_load_before": load, "commit_gb_before": rec.get("commit_gb"),
           "c_free_gb_before": rec.get("c_free_gb"), "sm_before": rec.get("sm"), "fb_before": rec.get("fb"),
           "error": err}
    append(row)
    log(f"slot {slot}: fold {fold} -> {status} in {wall} s (exit {code}) {cell}")
    return row, (results(fold)[new[0]] if len(new) == 1 and code != KILLED else None)


def next_variant(fold):
    done = closed_variants(fold)
    return next((v for v in VARIANTS if v not in done), VARIANTS[-1])


def run_fold(fold):
    """Launch the fold's cells until it is closed. Returns None, or an exit code that stops the driver."""
    bad_in_row = 0
    guard = 0
    while not fold_closed(fold) and guard < 10:
        guard += 1
        used, _, _ = budget()
        p = projection(next_variant(fold))
        if used + p > HARD_S:
            log(f"hard cap: used {used:.0f} s + projection {p:.0f} s > {HARD_S:.0f} s; stop inside fold {fold}")
            return 3
        row, r = launch(fold)
        if row["status"] == KILLED:
            log("STOP: C: fell below 5 GB during a launch")
            return 4
        if row["status"] == "done":
            bad_in_row = 0
            continue
        if row["status"] == "failed" and r is not None and not is_infra(r):
            log(f"FINDING: fold {fold} {row['cell_dir']} failed (not the machine): {row['error']}")
            bad_in_row = 0
            continue
        log(f"fold {fold}: {row['status']} looks like the machine's; one re-run")
        used, _, _ = budget()
        if used + p > HARD_S:
            log(f"hard cap: used {used:.0f} s + projection {p:.0f} s > {HARD_S:.0f} s; no re-run")
            return 3
        row2, _ = launch(fold, retry_of=str(row["slot"]))
        if row2["status"] == KILLED:
            log("STOP: C: fell below 5 GB during a launch")
            return 4
        if row2["status"] == "done":
            bad_in_row = 0
            continue
        bad_in_row += 1
        if bad_in_row >= 2 or row2["status"] in ("no_result", "several"):
            log(f"stop: two failures in a row at fold {fold} ({row['status']}, {row2['status']})")
            return 2
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-fifth-fold", action="store_true",
                    help="the lead's decision (SPEC): the 5th fold may start while used + m <= 10,800 s")
    args = ap.parse_args(argv)
    LOGS.mkdir(exist_ok=True)
    LOCK.write_text(json.dumps({"pid": os.getpid(), "start": datetime.now().isoformat(timespec="seconds"),
                                "job": "nt408_arm_lr_s2 GPU screen"}), encoding="utf-8")
    try:
        log(f"driver start: folds {FOLDS}, variants {VARIANTS}, cap {CAP_S:.0f} s, hard cap {HARD_S:.0f} s, "
            f"allow_fifth_fold {args.allow_fifth_fold}, store {STORE}")
        for fold in FOLDS:
            if fold_closed(fold):
                continue
            used, m, n_closed = budget()
            cap = HARD_S if (args.allow_fifth_fold and n_closed == MIN_FOLDS - 1) else CAP_S
            if used + m > cap:
                log(f"budget rule: used {used:.0f} s + m {m:.0f} s > {cap:.0f} s; stop before fold {fold} "
                    f"({n_closed} folds closed)")
                break
            log(f"fold {fold}: used {used:.0f} s, m {m:.0f} s, projected {used + m:.0f} s <= {cap:.0f} s")
            stop = run_fold(fold)
            if stop in (2, 4):
                return stop
            if stop == 3:
                break
        used, m, n_closed = budget()
        log(f"driver end: {n_closed} folds closed, GPU time used {used:.0f} s ({used / 60:.1f} min)")
        return 0 if n_closed >= MIN_FOLDS else 3
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
