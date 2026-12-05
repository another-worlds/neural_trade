"""nt107_nt395_s2 driver (SPEC "Folds", "GPU budget and stop rule"): one GPU cell at a time, fold by fold.

For each fold in the scenario's order, while the budget rule allows: three launches of
`neural-trade scenario run fold_specs/fold<f>.yaml --store <worktree>/runs --max-cells 1` (the engine takes the
fold's next unfinished cell: control, window_sigma, ratio_floor). Before every launch: the GPU is free (nvidia-smi dmon,
10 samples: median sm <= 30%, max fb <= 2000 MB), the Windows commit charge is under 60 GB and C: has at least 10 GB
free; otherwise it waits (60 s) and checks again; a failed check counts as busy.

Budget rule: before each fold, with m the median wall of the done cells so far (480 s before the first), the fold
starts only if the GPU time used (the sum of every launch's wall, failed ones included) plus 3 m is at most 9000 s.
After the first cell: if 15 m > 9000 s the screen cannot reach 5 folds; the driver stops (incomplete).

Failures: a launch whose cell failed in the machine (MemoryError and the other infrastructure signatures) or that left
no result.json is re-run once (`--retry-failed` for a failed cell); a preflight block or a hard monitor alarm is a
finding: recorded, not re-run (the engine then skips that cell). Two unexplained failures in a row stop the driver
(exit 2) for the experimenter to look.

Resumable: it re-reads cells_wall.tsv. Writes cells_wall.tsv and driver_log.txt next to this file; each launch's
console goes to logs/fold<f>.log (git-ignored).
Run (Git Bash, from anywhere): PYTHONIOENCODING=utf-8 python driver.py
"""
import csv
import ctypes
import glob
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
PY = "C:/Users/Step/miniforge3/envs/nt/python"
STORE = WT / "runs"
CELLS = STORE / "scenarios" / "nt107_nt395_s2"
SPEC = WT / "configs/scenarios/nt107_nt395_s2.yaml"
FOLDS = yaml.safe_load(SPEC.read_text(encoding="utf-8"))["folds"]
ARMS = ("control", "window_sigma", "ratio_floor")
TSV = HERE / "cells_wall.tsv"
LOG = HERE / "driver_log.txt"
LOGS = HERE / "logs"
CAP_S, M0_S, MIN_FOLDS = 9000.0, 480.0, 5
COLS = ["slot", "fold", "cell_dir", "start_local", "end_local", "wall_s", "exit", "status", "retry_of",
        "cpu_load_before", "commit_gb_before", "c_free_gb_before", "error"]
INFRA = ("MemoryError", "ResourceExhaustedError", "_ArrayMemoryError", "paging file", "Файл подкачки",
         "3221225477", "3221225725", "infrastructure_error", "OOM", "CUDA_ERROR_OUT_OF_MEMORY")


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


class _Mem(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def commit_gb():
    m = _Mem()
    m.dwLength = ctypes.sizeof(_Mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError("GlobalMemoryStatusEx failed")
    return (m.ullTotalPageFile - m.ullAvailPageFile) / 2 ** 30


def cpu_load():
    try:
        import psutil
        return float(psutil.cpu_percent(interval=3.0))
    except Exception:
        return float("nan")


def gpu_free():
    out = subprocess.run(["nvidia-smi", "dmon", "-s", "um", "-c", "10"], capture_output=True, text=True,
                         timeout=60).stdout
    rows = [ln.split() for ln in out.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    sm = [float(r[1]) for r in rows if len(r) > 7 and r[1] != "-"]
    fb = [float(r[7]) for r in rows if len(r) > 7 and r[7] != "-"]
    if len(sm) < 5 or len(fb) < 5:
        raise RuntimeError(f"nvidia-smi dmon gave {len(rows)} rows")
    return statistics.median(sm) <= 30 and max(fb) <= 2000, statistics.median(sm), max(fb)


def machine_ok():
    """(ok, record): a failed check counts as busy."""
    try:
        g_ok, sm, fb = gpu_free()
        cg = commit_gb()
        cf = shutil.disk_usage("C:/").free / 2 ** 30
    except Exception as e:     # noqa: BLE001
        return False, {"error": repr(e)}
    return g_ok and cg < 60.0 and cf >= 10.0, {"sm": sm, "fb": fb, "commit_gb": round(cg, 1), "c_free_gb": round(cf, 1)}


def wait_for_machine():
    n = 0
    while True:
        ok, rec = machine_ok()
        if ok:
            if n:
                log(f"machine free after {n} waits: {rec}")
            return rec
        if n % 10 == 0:
            log(f"machine busy, waiting: {rec}")
        n += 1
        time.sleep(60)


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


def fold_closed(fold):
    """Every arm has a result (done, or failed with a finding that is not re-run)."""
    arms = set()
    for p, r in results(fold).items():
        name = Path(p).parent.name
        for a in ARMS:
            if f"-{a}__f{fold}__s0-" in name and (r.get("status") == "done" or not is_infra(r)):
                arms.add(a)
    return arms == set(ARMS)


def is_infra(r):
    txt = json.dumps(r.get("error") or "") + json.dumps(r.get("report") or "")
    return any(s in txt for s in INFRA)


def launch(fold, retry_of=""):
    rec = wait_for_machine()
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
    t0, start = time.time(), datetime.now().isoformat(timespec="seconds")
    log(f"slot {slot}: fold {fold} launching (retry_of={retry_of or '-'}) cpu {load} {rec}")
    with open(LOGS / f"fold{fold}.log", "a", encoding="utf-8") as fh:
        fh.write(f"\n===== slot {slot} {start} {' '.join(cmd)}\n")
        fh.flush()
        try:
            code = subprocess.run(cmd, cwd=str(WT), env=env, stdout=fh, stderr=subprocess.STDOUT,
                                  timeout=2400).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    wall = round(time.time() - t0, 1)
    new = sorted(set(results(fold)) - before)
    if len(new) == 1:
        r = results(fold)[new[0]]
        status, cell, err = r.get("status"), Path(new[0]).parent.name, json.dumps(r.get("error"))[:300]
    else:
        status, cell, err = ("no_result" if not new else "several"), ";".join(Path(p).parent.name for p in new), ""
    row = {"slot": slot, "fold": fold, "cell_dir": cell, "start_local": start,
           "end_local": datetime.now().isoformat(timespec="seconds"), "wall_s": wall, "exit": code,
           "status": status, "retry_of": retry_of, "cpu_load_before": load, "commit_gb_before": rec.get("commit_gb"),
           "c_free_gb_before": rec.get("c_free_gb"), "error": err}
    append(row)
    log(f"slot {slot}: fold {fold} -> {status} in {wall} s (exit {code}) {cell}")
    return row, (results(fold)[new[0]] if len(new) == 1 else None)


def budget():
    rs = rows()
    used = sum(float(r["wall_s"]) for r in rs)
    walls = [float(r["wall_s"]) for r in rs if r["status"] == "done"]
    m = statistics.median(walls) if walls else M0_S
    return used, m


def main():
    log(f"driver start: folds {FOLDS}, cap {CAP_S} s, store {STORE}")
    bad_in_row = 0
    complete = 0
    for fold in FOLDS:
        if fold_closed(fold):
            complete += 1
            continue
        used, m = budget()
        if used + 3 * m > CAP_S:
            log(f"budget rule: used {used:.0f} s + 3 x {m:.0f} s > {CAP_S:.0f} s; stop before fold {fold} "
                f"({complete} folds complete)")
            break
        log(f"fold {fold}: used {used:.0f} s, m {m:.0f} s, projected {used + 3 * m:.0f} s <= {CAP_S:.0f} s")
        guard = 0
        while not fold_closed(fold) and guard < 6:
            guard += 1
            row, r = launch(fold)
            if row["status"] == "done":
                bad_in_row = 0
                walls = [float(x["wall_s"]) for x in rows() if x["status"] == "done"]
                if len(walls) == 1 and 15 * walls[0] > CAP_S:
                    log(f"first cell took {walls[0]:.0f} s: 15 x m > {CAP_S:.0f} s, fewer than {MIN_FOLDS} folds "
                        "fit; stop (incomplete)")
                    return 3
                continue
            if row["status"] == "failed" and r is not None and not is_infra(r):
                log(f"FINDING: fold {fold} {row['cell_dir']} failed (not the machine): {row['error']}")
                bad_in_row = 0
                continue
            # the machine's failure, or no result: one re-run
            log(f"fold {fold}: {row['status']} looks like the machine's; one re-run")
            row2, r2 = launch(fold, retry_of=str(row["slot"]))
            if row2["status"] == "done":
                bad_in_row = 0
                continue
            bad_in_row += 1
            if bad_in_row >= 2 or row2["status"] in ("no_result", "several"):
                log(f"stop: two failures in a row at fold {fold} ({row['status']}, {row2['status']})")
                return 2
        if fold_closed(fold):
            complete += 1
    used, m = budget()
    log(f"driver end: {complete} folds closed, GPU time used {used:.0f} s ({used / 3600:.2f} h)")
    return 0 if complete >= MIN_FOLDS else 3


if __name__ == "__main__":
    sys.exit(main())
