"""monitor_v6 (NT-421) driver: SPEC.md "The cells" and "GPU budget and the machine" (runs/experiments/monitor_v6/).

The 27 items of order.json (make_cell_specs.py), in the SPEC's launch order, one cell at a time (no pair mode). Each
launch is one engine process on one per-cell spec: `neural-trade scenario run <cell spec> --store <worktree>/runs
--max-cells 1`, from the pinned worktree.

- **Pin.** At start the driver records HEAD (the commit after v6, SPEC Order 6). Before every launch, HEAD must still
  be that commit and no tracked file may differ from it; else it stops (exit 7). Every run id carries the pinned sha.
- **Gates before each launch** (machine.wait_for): no `nt` process on the GPU and the GPU idle (dmon), commit charge
  under 55 GB, C: at least 10 GB free, no full `pytest -n` suite. While a cell runs, C: is read every 15 s; below 5 GB
  the cell's process tree is killed and the driver stops (exit 4).
- **Budget.** GPU time is the occupancy: the union of the launch intervals. A launch starts only if the occupancy so far
  plus the item's projection is at most 10,260 s (the cap is 10,800 s). The projection is the longest done wall so far
  among this study's cells of the item's kind (pc, pe10, lr, heldout); before the first: 450, 900, 650 and 555 s. The
  first item that does not fit stops the driver (exit 3); items are not skipped.
- **The window.** `--not-after` (local time, ISO): no launch whose projected end (now + projection) is past it (exit 3).
  The driver is resumable: it re-reads cells_wall.tsv, so the next window resumes at the first open item.
- **The positive control** (slot 1). After the PC's launch ends, its live alarms.jsonl must show grad_share_low at
  alarm epoch 4 and step 172 and no grad_share_low alarm at epochs 1-3 (SPEC analysis 4). A failure, or a PC that
  does not end done, stops the driver before any further cell (exit 6).
- **Failures.** A launch that failed in the machine (a MemoryError or commit-limit signature, a GPU out-of-memory
  error, no result.json, a timeout, a kill by the C: guard) is re-run once, alone (`--retry-failed`); both launches
  count. A launch that ends abnormally while `logs/MANUAL_STOP` exists is recorded as `manual_stop` with the file's
  text as its reason, and the driver stops (exit 8); the reason decides a re-run (a reason that starts "machine:" is a
  machine failure, else a finding). Any other failure is a finding: recorded, not re-run (a preflight block of a
  stress cell included). Two failures in a row of one item stop the driver (exit 2).
- **Records.** cells_wall.tsv and driver_log.txt here; each launch's console in logs/<launch>_<item>.log, nvidia-smi
  samples (utilization, memory, PCIe link) in logs/gpu_<launch>.csv, and the lock file logs/GPU_JOB.lock (logs/ is
  git-ignored). It records statuses only, no detector value of any cell, except the PC's pass rule.

Run (Git Bash): PYTHONIOENCODING=utf-8 python driver.py --not-after 2026-12-09T09:00 [--dry-run]
Exit: 0 every item closed; 3 the budget or the window; 2 two failures of one item; 4 C: low; 5 a lock file exists;
6 the PC failed; 7 the pin changed; 8 a manual stop.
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
TSV = HERE / "cells_wall.tsv"
LOG = HERE / "driver_log.txt"
LOGS = HERE / "logs"
LOCK = LOGS / "GPU_JOB.lock"
MANUAL = LOGS / "MANUAL_STOP"
CAP_S, LAUNCH_CAP_S = 10800.0, 10260.0
PROJ0 = {"pc": 450.0, "pe10": 900.0, "lr": 650.0, "heldout": 555.0}
CELL_TIMEOUT_S = 3600.0
COMMIT_LIMIT = ("MemoryError", "_ArrayMemoryError", "paging file", "Файл подкачки", "3221225477", "3221225725",
                "infrastructure_error")
GPU_OOM = ("ResourceExhaustedError", "OOM when allocating", "CUDA_ERROR_OUT_OF_MEMORY", "out of memory",
           "failed to allocate")
COLS = ["launch", "slot", "item", "label", "kind", "scenario", "variant", "fold", "seed", "window", "pin", "cell_dir",
        "start_local", "end_local", "t_start", "t_end", "wall_s", "exit", "status", "infra", "gpu_oom", "manual_stop",
        "retry_of", "cpu_load_before", "commit_gb_before", "c_free_gb_before", "sm_before", "fb_before",
        "gpu_mem_peak_mib", "pcie_min", "error"]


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


def occupancy():
    spans = sorted((float(r["t_start"]), float(r["t_end"])) for r in rows())
    total, cur = 0.0, None
    for a, b in spans:
        if cur is None or a > cur[1]:
            if cur is not None:
                total += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    return total + (cur[1] - cur[0] if cur else 0.0)


def projection(kind):
    walls = [float(r["wall_s"]) for r in rows() if r["kind"] == kind and r["status"] == "done"]
    return max(walls) if walls else PROJ0[kind]


def next_item():
    for x in ITEMS:
        if not closed(x["id"]):
            return x
    return None


# ----------------------------------------------------------------------------------------------- git pin
def git(*args):
    return subprocess.run(["git", *args], cwd=str(WT), capture_output=True, text=True).stdout.strip()


def pin_state():
    head = git("rev-parse", "HEAD")
    dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], cwd=str(WT)) != 0
    return head, dirty


# ----------------------------------------------------------------------------------------------- one launch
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
    infra = status in ("no_result", M.TIMEOUT, M.KILLED) or gpu_oom or commit
    manual = ""
    if status != "done" and MANUAL.exists():
        manual = MANUAL.read_text(encoding="utf-8").strip().replace("\t", " ").replace("\n", " ") or "no reason given"
        status = "manual_stop"
        infra = manual.lower().startswith("machine:")
    return {"cell_dir": cell, "status": status, "error": err.replace("\t", " ").replace("\n", " "),
            "infra": "1" if infra else "0", "gpu_oom": "1" if gpu_oom else "0", "manual_stop": manual}


def smi_summary(path: Path):
    peak, gens = "", []
    try:
        vals = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5 and parts[2].split(" ")[0].isdigit():
                vals.append(int(parts[2].split(" ")[0]))
                gens.append(f"gen{parts[3]}x{parts[4]}")
        peak = max(vals) if vals else ""
    except OSError:
        pass
    return peak, (min(gens) if gens else "")


def run_one(x, pin, rec, load):
    rs = rows()
    launch = len(rs) + 1
    prev = launches(x["id"])
    retry_of = prev[-1]["launch"] if prev else ""
    LOGS.mkdir(exist_ok=True)
    tag = x["id"].replace(":", "_").replace(chr(39), "p")
    smi_path = LOGS / f"gpu_{launch}.csv"
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used,pcie.link.gen.current,"
                            "pcie.link.width.current", "--format=csv,noheader", "-lms", "2000"],
                           stdout=open(smi_path, "w", encoding="utf-8"), stderr=subprocess.DEVNULL)
    env = dict(os.environ, PYTHONPATH=str(WT / "src"), PYTHONIOENCODING="utf-8")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    console = LOGS / f"{launch}_{tag}.log"
    before = cell_dirs(x)
    cmd = [PY, "-m", "neural_trade.cli", "scenario", "run", str(WT / x["spec"]), "--store", str(STORE),
           "--max-cells", "1"]
    if retry_of:
        cmd.append("--retry-failed")
    fh = open(console, "a", encoding="utf-8")
    fh.write(f"===== {datetime.now().isoformat(timespec='seconds')} {' '.join(cmd)}\n")
    fh.flush()
    start = datetime.now().isoformat(timespec="seconds")
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=str(WT), env=env, stdout=fh, stderr=subprocess.STDOUT)
    again = f" (re-run of launch {retry_of})" if retry_of else ""
    log(f"launch {launch}: slot {x['slot']} {x['id']} ({x['kind']}) started{again}")
    code, wall = M.watch(p, t0, timeout_s=CELL_TIMEOUT_S, log=log)
    fh.close()
    try:
        smi.terminate()
    except Exception:              # noqa: BLE001
        pass
    peak, pcie = smi_summary(smi_path)
    c = classify(x, before, code, console)
    row = {"launch": launch, "slot": x["slot"], "item": x["id"], "label": x["label"], "kind": x["kind"],
           "scenario": x["scenario"], "variant": x["variant"], "fold": x["fold"], "seed": x["seed"],
           "window": x["window"], "pin": pin[:8], "start_local": start,
           "end_local": datetime.fromtimestamp(t0 + wall).isoformat(timespec="seconds"), "t_start": round(t0, 1),
           "t_end": round(t0 + wall, 1), "wall_s": wall, "exit": code, "retry_of": retry_of, "cpu_load_before": load,
           "commit_gb_before": rec.get("commit_gb"), "c_free_gb_before": rec.get("c_free_gb"),
           "sm_before": rec.get("sm"), "fb_before": rec.get("fb"), "gpu_mem_peak_mib": peak, "pcie_min": pcie, **c}
    append(row)
    log(f"launch {launch}: {x['id']} -> {c['status']} in {wall} s (exit {code}, infra {c['infra']}, gpu_oom "
        f"{c['gpu_oom']}{', manual stop: ' + c['manual_stop'] if c['manual_stop'] else ''}) {c['cell_dir']}")
    return code, c


def pc_check(x, c):
    """SPEC analysis 4: (pass, evidence) from the PC's live alarms.jsonl."""
    if c["status"] != "done" or not c["cell_dir"] or ";" in c["cell_dir"]:
        return False, f"the PC did not end done in one cell directory: {c['status']} {c['cell_dir']}"
    path = STORE / "scenarios" / x["scenario"] / c["cell_dir"] / "alarms.jsonl"
    alarms = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                alarms.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    gl = [a for a in alarms if a.get("detector") == "grad_share_low" and a.get("severity") in ("soft", "hard")]
    early = [a for a in gl if int(a.get("epoch") or 0) <= 3]
    at3 = [a for a in gl if int(a.get("epoch") or 0) == 4 and int(a.get("step") or 0) == 172]
    ev = "grad_share_low alarms (epoch, step, value): " + str([(a.get("epoch"), a.get("step"), a.get("value"))
                                                                for a in gl])
    return bool(at3) and not early, ev


# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--not-after", required=True, help="local time (ISO): no launch may end, as projected, after it")
    ap.add_argument("--dry-run", action="store_true", help="print the next item, the budget and the gates; no launch")
    args = ap.parse_args(argv)
    not_after = datetime.fromisoformat(args.not_after)
    head, dirty = pin_state()
    if args.dry_run:
        x = next_item()
        print("next:", x and x["id"], "occupancy", round(occupancy()), "projection", x and projection(x["kind"]),
              "pin", head[:8], "dirty", dirty, "not after", not_after.isoformat())
        print("gates:", M.can_launch())
        return 0
    LOGS.mkdir(exist_ok=True)
    if LOCK.exists():
        log(f"a lock file exists ({LOCK.read_text(encoding='utf-8')}); refusing to start a second driver")
        return 5
    if dirty:
        log(f"the worktree has tracked changes against HEAD {head[:8]}: no pin; stop")
        return 7
    LOCK.write_text(json.dumps({"pid": os.getpid(), "start": datetime.now().isoformat(timespec="seconds"),
                                "job": "monitor_v6 (NT-421) GPU cells", "worktree": str(WT), "pin": head}),
                    encoding="utf-8")
    try:
        log(f"driver start: {len(ITEMS)} items, pin {head}, cap {CAP_S:.0f} s, launch cap {LAUNCH_CAP_S:.0f} s, "
            f"not after {not_after.isoformat()}, store {STORE}; occupancy so far {occupancy():.0f} s")
        while True:
            x = next_item()
            if x is None:
                log(f"every item closed; occupancy {occupancy():.0f} s")
                return 0
            proj = projection(x["kind"])
            occ = occupancy()
            if occ + proj > LAUNCH_CAP_S:
                left = [y["id"] for y in ITEMS if not closed(y["id"])]
                log(f"budget rule: occupancy {occ:.0f} s + projection {proj:.0f} s > {LAUNCH_CAP_S:.0f} s; stop. "
                    f"Not launched: {left}")
                return 3
            deadline = not_after.timestamp() - proj
            if time.time() > deadline:
                left = [y["id"] for y in ITEMS if not closed(y["id"])]
                log(f"window: now + projection {proj:.0f} s is past {not_after.isoformat()}; stop. Open: {left}")
                return 3
            ok, rec = M.wait_for(log, deadline=deadline)
            if not ok or time.time() > deadline:
                left = [y["id"] for y in ITEMS if not closed(y["id"])]
                log(f"window: the machine was busy until the last launch time for {x['id']}; stop. Open: {left}")
                return 3
            h2, d2 = pin_state()
            if h2 != head or d2:
                log(f"the pin changed: HEAD {h2[:8]} (pinned {head[:8]}), tracked changes {d2}; stop")
                return 7
            load = M.cpu_load()
            code, c = run_one(x, head, rec, load)
            if code == M.KILLED:
                log("STOP: C: fell below 5 GB during a launch")
                return 4
            if c["status"] == "manual_stop":
                log(f"STOP: manual stop of {x['id']}: {c['manual_stop']}")
                return 8
            ls = launches(x["id"])
            if x["kind"] == "pc":
                if c["status"] != "done" and c["infra"] == "1" and sum(r["infra"] == "1" for r in ls) < 2:
                    log(f"the PC failed in the machine ({c['status']}); it is re-run once")
                    continue
                ok_pc, ev = pc_check(x, c)
                log(f"PC {'PASS' if ok_pc else 'FAIL'}: {ev}")
                if not ok_pc:
                    log("STOP: the positive control failed; no further cell (SPEC analysis 4)")
                    return 6
                continue
            if sum(r["status"] != "done" for r in ls) >= 2:
                log(f"STOP: {x['id']} failed twice in a row: {[r['status'] for r in ls]}")
                return 2
            if ls and ls[-1]["status"] != "done" and ls[-1]["infra"] == "0":
                log(f"FINDING: {x['id']} failed, not the machine's: {ls[-1]['error']}")
    except M.MachineStop as e:
        log(f"STOP: {e}")
        return 4
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
