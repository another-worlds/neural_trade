"""monitor_v5 (NT-356) driver: SPEC "The cells" and "GPU budget and the machine" (runs/experiments/monitor_v5/SPEC.md).

Items come from order.json (make_cell_specs.py): phase P (det_off, then det_on), phase I (nll_x1000 and dir_x0001), then
the calibration (C) and held-out (H) cells interleaved three to one. Each launch is one engine process on one per-cell
spec: `neural-trade scenario run <cell spec> --store <worktree>/runs --max-cells 1`.

- Cells launch only when none of this study's cells runs: phase P one at a time; phase I as a pair launched
  together (the test of two cells sharing the GPU). When the pair's gates are not met, the next C/H item runs alone
  first, so the GPU does not wait (at most 4 such deferrals; then phase I runs serially and the study stays serial).
  Phases C and H run in pairs of consecutive items in pair mode, one at a time in serial mode. Pair mode
  holds if both phase I cells end done with no GPU out-of-memory signature; any later GPU out-of-memory switches to
  serial mode. In pair mode a pair that fails a gate a single cell passes launches its first item alone.
- Gates before each launch: machine.wait_for (GPU free, commit now + 19 GB per cell <= 74 GB, C: >= 10 GB free, a
  single cell while a `pytest -n` run is on the machine). While cells run, C: is read every 15 s; below 5 GB every cell is
  killed and the driver stops (exit 4).
- Budget: GPU time is the occupancy, the sum over launch groups of (last exit - first launch), since groups never
  overlap. A group launches only if occupancy + projection <= 10,260 s. Projection: phase P 600 s, phase I 600 s; in
  pair mode the longest C/H pair span so far (1,000 s before the first), in serial mode the longest C/H single wall so far
  (650 s before the first). No launch after 08:30 local on 2026-12-09.
- Failures: a cell that failed in the machine (commit-limit or GPU out-of-memory signatures, a timeout, no result.json)
  is re-run once, alone; both launches count. Any other failure is a finding, recorded and not re-run. A second machine
  failure of one item stops the driver (exit 2) for the experimenter.
- Resumable: it re-reads cells_wall.tsv. It writes cells_wall.tsv and driver_log.txt here, each launch's console to
  logs/<slot>_<item>.log, nvidia-smi samples to logs/gpu_group<g>.csv and a lock file logs/GPU_JOB.lock (logs/ is
  git-ignored). It prints and records statuses only: no detector value of any cell.

Run (Git Bash): PYTHONIOENCODING=utf-8 python driver.py [--dry-run]
Exit: 0 every item closed; 3 stopped by the budget or the clock; 2 two machine failures of one item; 4 C: low.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import machine as M

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
PY = "C:/Users/Step/miniforge3/envs/nt/python"
STORE = WT / "runs"
ITEMS = json.loads((HERE / "order.json").read_text(encoding="utf-8"))
BY_ID = {x["id"]: x for x in ITEMS}
TSV = HERE / "cells_wall.tsv"
LOG = HERE / "driver_log.txt"
LOGS = HERE / "logs"
LOCK = LOGS / "GPU_JOB.lock"
CAP_S, LAUNCH_CAP_S = 10800.0, 10260.0
PROJ0 = {"P": 600.0, "I": 600.0, "pair": 1000.0, "single": 650.0}
CELL_TIMEOUT_S = 3600.0
I_PAIR_MAX_WAIT_S = 900.0
MAX_I_DEFERRALS = 4
NO_LAUNCH_AFTER = datetime(2026, 12, 9, 8, 30)
COMMIT_LIMIT = ("MemoryError", "_ArrayMemoryError", "paging file", "Файл подкачки", "3221225477", "3221225725",
                "infrastructure_error")
GPU_OOM = ("ResourceExhaustedError", "OOM when allocating", "CUDA_ERROR_OUT_OF_MEMORY", "out of memory",
           "failed to allocate")
COLS = ["slot", "group", "kind", "item", "phase", "scenario", "variant", "fold", "seed", "window", "cell_dir",
        "start_local", "end_local", "t_start", "t_end", "wall_s", "exit", "status", "infra", "gpu_oom", "retry_of",
        "cpu_load_before", "commit_gb_before", "c_free_gb_before", "sm_before", "fb_before", "pytest_n_before",
        "gpu_mem_peak_mib", "error"]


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


# ----------------------------------------------------------------------------------------------- state from the TSV
def launches(item_id):
    return [r for r in rows() if r["item"] == item_id]


def closed(item_id):
    ls = launches(item_id)
    return any(r["status"] == "done" for r in ls) or any(r["status"] != "done" and r["infra"] == "0" for r in ls) \
        or sum(r["infra"] == "1" for r in ls) >= 2


def needs_retry(item_id):
    ls = launches(item_id)
    return bool(ls) and not closed(item_id) and sum(r["infra"] == "1" for r in ls) == 1


def occupancy():
    spans = {}
    for r in rows():
        g = r["group"]
        a, b = float(r["t_start"]), float(r["t_end"])
        lo, hi = spans.get(g, (a, b))
        spans[g] = (min(lo, a), max(hi, b))
    return sum(hi - lo for lo, hi in spans.values())


def pair_mode():
    """Pair mode holds when both phase I cells ended done together in one group with no GPU out-of-memory, and no later
    launch saw a GPU out-of-memory signature."""
    rs = rows()
    i_rows = [r for r in rs if r["phase"] == "I"]
    first_group = [r for r in i_rows if r["kind"] == "I"]
    ok = len(first_group) == 2 and all(r["status"] == "done" and r["gpu_oom"] == "0" for r in first_group)
    return ok and not any(r["gpu_oom"] == "1" for r in rs)


def projection(kind):
    rs = rows()
    if kind in ("P", "I"):
        return PROJ0[kind]
    ch = [r for r in rs if r["phase"] in ("C", "H") and r["status"] == "done"]
    if kind == "pair":
        spans = {}
        for r in ch:
            if r["kind"] == "pair":
                g = r["group"]
                a, b = float(r["t_start"]), float(r["t_end"])
                lo, hi = spans.get(g, (a, b))
                spans[g] = (min(lo, a), max(hi, b))
        return max([hi - lo for lo, hi in spans.values()], default=PROJ0["pair"])
    return max([float(r["wall_s"]) for r in ch if r["kind"] == "single"], default=PROJ0["single"])


def next_group(defer_i=False):
    """(kind, [items]) of the next launch, or (None, []) when every item is closed. With defer_i (the phase I pair waits
    for its gates), the next C/H item comes instead of the pair, alone."""
    for x in ITEMS:
        if x["phase"] == "P" and not closed(x["id"]):
            return "P", [x]
    i_items = [x for x in ITEMS if x["phase"] == "I"]
    if not any(launches(x["id"]) for x in i_items) and not defer_i:
        return "I", i_items
    for x in ITEMS:                                    # a re-run (or a phase I cell left over) goes first, alone
        if x["phase"] != "P" and needs_retry(x["id"]):
            return "single", [x]
    for x in i_items:
        if not launches(x["id"]) and not defer_i and any(launches(y["id"]) for y in i_items):
            return "single", [x]
    if defer_i:
        pending = [x for x in ITEMS if x["phase"] in ("C", "H") and not launches(x["id"])]
        return ("single", pending[:1]) if pending else ("I", i_items)
    pending = [x for x in ITEMS if x["phase"] in ("C", "H") and not launches(x["id"])]
    if not pending:
        return None, []
    if pair_mode() and len(pending) >= 2:
        return "pair", pending[:2]
    return "single", pending[:1]


# ----------------------------------------------------------------------------------------------- one launch group
def cell_dirs(x):
    d = STORE / "scenarios" / x["scenario"]
    key = f"-{x['variant']}__f{x['fold']}__s{x['seed']}-"
    return {p.name for p in d.glob("*") if p.is_dir() and key in p.name} if d.exists() else set()


def classify(x, before, code, console: Path):
    new = sorted(cell_dirs(x) - before)
    text = console.read_text(encoding="utf-8", errors="replace") if console.exists() else ""
    status, err, cell = "no_result", "", ";".join(new)
    if code in (M.KILLED, M.TIMEOUT):
        status = str(code)
    elif len(new) == 1:
        rp = STORE / "scenarios" / x["scenario"] / new[0] / "result.json"
        if rp.exists():
            r = json.loads(rp.read_text(encoding="utf-8"))
            status = r.get("status") or "unknown"
            err = json.dumps(r.get("error"), ensure_ascii=False)[:400] if r.get("error") else ""
    elif len(new) > 1:
        status = "several"
    blob = err + "\n" + text[-20000:]
    gpu_oom = status != "done" and any(s in blob for s in GPU_OOM)
    commit = status != "done" and any(s in blob for s in COMMIT_LIMIT)
    infra = status in ("no_result", M.TIMEOUT) or gpu_oom or commit
    return {"cell_dir": cell, "status": status, "error": err.replace("\t", " ").replace("\n", " "),
            "infra": "1" if infra else "0", "gpu_oom": "1" if gpu_oom else "0"}


def gpu_peak(path: Path):
    try:
        vals = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[2].split(" ")[0].isdigit():
                vals.append(int(parts[2].split(" ")[0]))
        return max(vals) if vals else ""
    except OSError:
        return ""


def run_group(kind, group, rec, load):
    rs = rows()
    slot0 = len(rs) + 1
    gid = str(1 + max([int(r["group"]) for r in rs], default=0))
    LOGS.mkdir(exist_ok=True)
    smi_path = LOGS / f"gpu_group{gid}.csv"
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,pcie.link.gen.current,"
                            "pcie.link.width.current", "--format=csv,noheader", "-lms", "2000"],
                           stdout=open(smi_path, "w", encoding="utf-8"), stderr=subprocess.DEVNULL)
    env = dict(os.environ, PYTHONPATH=str(WT / "src"), PYTHONIOENCODING="utf-8")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    procs, meta = {}, {}
    for i, x in enumerate(group):
        slot = slot0 + i
        retry_of = ""
        prev = launches(x["id"])
        if prev:
            retry_of = prev[-1]["slot"]
        console = LOGS / f"{slot}_{x['id'].replace(':', '_').replace(chr(39), 'p')}.log"
        before = cell_dirs(x)
        cmd = [PY, "-m", "neural_trade.cli", "scenario", "run", str(WT / x["spec"]), "--store", str(STORE),
               "--max-cells", "1"]
        if retry_of:
            cmd.append("--retry-failed")
        fh = open(console, "a", encoding="utf-8")
        fh.write(f"===== {datetime.now().isoformat(timespec='seconds')} {' '.join(cmd)}\n")
        fh.flush()
        t0 = time.time()
        p = subprocess.Popen(cmd, cwd=str(WT), env=env, stdout=fh, stderr=subprocess.STDOUT)
        procs[x["id"]] = (p, t0)
        meta[x["id"]] = {"slot": slot, "x": x, "before": before, "console": console, "fh": fh, "retry_of": retry_of,
                         "start": datetime.now().isoformat(timespec="seconds")}
        again = f" (re-run of slot {retry_of})" if retry_of else ""
        log(f"slot {slot} (group {gid}, {kind}): {x['id']} launched{again}")
    res = M.watch(procs, timeout_s=CELL_TIMEOUT_S, log=log)
    try:
        smi.terminate()
    except Exception:              # noqa: BLE001
        pass
    peak = gpu_peak(smi_path)
    killed = False
    for xid, (code, wall) in res.items():
        m = meta[xid]
        m["fh"].close()
        x = m["x"]
        c = classify(x, m["before"], code, m["console"])
        t0 = procs[xid][1]
        row = {"slot": m["slot"], "group": gid, "kind": kind, "item": xid, "phase": x["phase"],
               "scenario": x["scenario"], "variant": x["variant"], "fold": x["fold"], "seed": x["seed"], "window": x["window"],
               "start_local": m["start"], "end_local": datetime.fromtimestamp(t0 + wall).isoformat(timespec="seconds"),
               "t_start": round(t0, 1), "t_end": round(t0 + wall, 1), "wall_s": wall, "exit": code,
               "retry_of": m["retry_of"], "cpu_load_before": load, "commit_gb_before": rec.get("commit_gb"),
               "c_free_gb_before": rec.get("c_free_gb"), "sm_before": rec.get("sm"), "fb_before": rec.get("fb"),
               "pytest_n_before": len(rec.get("pytest_n") or []), "gpu_mem_peak_mib": peak, **c}
        append(row)
        log(f"slot {m['slot']}: {xid} -> {c['status']} in {wall} s (exit {code}, infra {c['infra']}, gpu_oom "
            f"{c['gpu_oom']}) {c['cell_dir']}")
        killed = killed or code == M.KILLED
    return killed


# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print the next group, the budget and the gates; no launch")
    args = ap.parse_args(argv)
    if args.dry_run:
        kind, group = next_group()
        print("next:", kind, [x["id"] for x in group], "occupancy", round(occupancy()), "projection",
              projection(kind) if kind else None, "pair_mode", pair_mode())
        print("gates for 2:", M.allowed_cells(2))
        return 0
    LOGS.mkdir(exist_ok=True)
    if LOCK.exists():
        log(f"a lock file exists ({LOCK.read_text(encoding='utf-8')}); refusing to start a second driver")
        return 5
    LOCK.write_text(json.dumps({"pid": os.getpid(), "start": datetime.now().isoformat(timespec="seconds"),
                                "job": "monitor_v5 (NT-356) GPU cells", "worktree": str(WT)}), encoding="utf-8")
    try:
        log(f"driver start: {len(ITEMS)} items, cap {CAP_S:.0f} s, launch cap {LAUNCH_CAP_S:.0f} s, store {STORE}")
        i_serial = False
        i_deferrals = 0
        while True:
            if datetime.now() >= NO_LAUNCH_AFTER:
                log("clock: no launch after 08:30; stop")
                return 3
            kind, group = next_group()
            if kind is None:
                log(f"every item closed; occupancy {occupancy():.0f} s")
                return 0
            if kind == "I" and i_serial:
                kind, group = "single", group[:1]
            elif kind == "I":
                try:
                    k2, rec2 = M.allowed_cells(2)
                except M.MachineStop:
                    raise
                except Exception as e:     # noqa: BLE001  a failed check counts as busy
                    k2, rec2 = 0, {"error": repr(e)}
                if k2 < 2:
                    dk, dgroup = next_group(defer_i=True)
                    if i_deferrals < MAX_I_DEFERRALS and dk == "single" and dgroup[0]["phase"] in ("C", "H"):
                        i_deferrals += 1
                        log(f"phase I pair: gates not met now ({rec2}); deferral {i_deferrals} of "
                            f"{MAX_I_DEFERRALS}: {dgroup[0]['id']} runs alone first")
                        kind, group = dk, dgroup
                    elif i_deferrals >= MAX_I_DEFERRALS:
                        log(f"phase I pair: gates not met after {MAX_I_DEFERRALS} deferrals; phase I runs serially "
                            "and the study stays in serial mode")
                        i_serial = True
                        kind, group = "single", group[:1]
            proj = projection(kind)
            occ = occupancy()
            if occ + proj > LAUNCH_CAP_S:
                left = [x["id"] for x in ITEMS if not launches(x["id"])]
                log(f"budget rule: occupancy {occ:.0f} s + projection {proj:.0f} s > {LAUNCH_CAP_S:.0f} s; stop. "
                    f"Not launched: {left}")
                return 3
            if kind == "I":
                k, rec = M.wait_for(2, log, max_wait_s=I_PAIR_MAX_WAIT_S, min_k=2)
                if k < 2:
                    log("phase I: the pair's gates did not pass within 15 minutes; phase I runs serially and the "
                        "study stays in serial mode")
                    i_serial = True
                    continue
            elif kind == "pair":
                k, rec = M.wait_for(2, log)
                if k == 1:
                    kind, group = "single", group[:1]
                    log(f"pair gates fail, a single cell passes: {group[0]['id']} launches alone")
            else:
                k, rec = M.wait_for(1, log)
            load = M.cpu_load()
            killed = run_group(kind, group, rec, load)
            if killed:
                log("STOP: C: fell below 5 GB during a launch")
                return 4
            for x in group:
                ls = launches(x["id"])
                if sum(r["infra"] == "1" for r in ls) >= 2:
                    log(f"STOP: {x['id']} failed in the machine twice: {[r['status'] for r in ls]}")
                    return 2
                if ls and ls[-1]["status"] != "done" and ls[-1]["infra"] == "0":
                    log(f"FINDING: {x['id']} failed, not the machine's: {ls[-1]['error']}")
            if kind == "I":
                log(f"phase I done: pair mode {'ON' if pair_mode() else 'OFF'}")
    except M.MachineStop as e:
        log(f"STOP: {e}")
        return 4
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
