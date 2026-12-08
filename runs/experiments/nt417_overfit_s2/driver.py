"""nt417_overfit_s2 driver (SPEC "GPU budget and stop rule", with the lead's message of 2026-12-09): one GPU cell at a
time, in the SPEC's fixed queue.

Deviation from the SPEC, by the lead's instruction: ONE cell at a time (the SPEC allowed two). NT-356 measured that two
cells in parallel over-fill the GPU memory on this layout (2 x 9,404 MB TF pools on a 12,282 MiB card), with no OOM error
and each cell at about half speed (branch nt-356, runs/experiments/monitor_v5/REPORT.md, "Deviations" 1). So the second
slot, its F1 memory check and the 2-slot gain g are not used (g = 1), and GPU time is the sum of the launches' walls,
which with one slot equals the union of their intervals. The lead read the cap as 180 summed cell-minutes, the core arms
first, train60 only if the core leaves room (by the SPEC's tail rule).

Each launch is `neural-trade scenario run cell_specs/<arm>_f<f>.yaml --store <worktree>/runs --claim-cells` (one
cell; `--retry-failed` on a re-run). The queue (SPEC):
  1. train90 f-8, compact f-8, compact f-4, train90 f-4, compact f-2, train90 f-2, compact f-6, train90 f-6, compact f-5,
     train90 f-5;
  2. compact f-9, compact f-10;
  3. fold -7: control, train90, compact; then fold -3, the same;
  4. the tail: train60 on -8, -4, -2, -6, -5 and -9, then -7 and -3 if their control cells are done.
The rules, with `used` the GPU time so far (every launch's wall, failed launches included) and w an arm's projected
wall (the median wall of its done cells; before its first: control 7.5, compact 8.0, train60 11.5, train90 15.5 min):
- every launch: only if used + w <= 180 min; a cell that fails this is dropped with the later cells of its arm, and the
  driver goes on with the next cell of another arm;
- a fold with a new control cell (-7, -3) starts only if used + the sum of w over its cells still allowed (control, and
  train90 and compact unless dropped) <= 180 min, and only if at least one arm cell remains; an arm cell of such a fold
  runs only if the fold's control cell is done;
- the tail starts only if used + 5 x w_train60 <= 180 min, w_train60 the mean of the median walls of the done train90 and
  compact cells; then each train60 cell follows the launch rule.
Which cells run is decided by time alone; no number of a cell is read here (only its status and error).

Before every launch (nt417_machine.wait_gpu_gate): the GPU free (nvidia-smi dmon, 10 samples: median sm <= 30%, max fb
<= 2000 MB), the commit charge under 55 GB, C: at least 10 GB free, no pytest run with -n; otherwise it waits 60 s (waits
are not GPU time). The CPU load, the commit, C:, and the PCIe link are recorded at each launch; the commit, C:, fb, sm and
the link every minute while a cell runs (machine_log.tsv), and each launch's peak commit.
While a cell runs: C: below 5 GB kills it, its wall counts, and the driver stops (exit 4); a launch older than 45 minutes
is killed and treated as a machine failure.
Failures: a machine failure (the infrastructure signatures in result.json or the console, a crash exit code, the
45-minute kill) is re-run once, both launches count, and a second one loses that fold for that arm. A failed cell whose
error is not the machine's (a preflight block, a hard alarm, a non-finite loss) is a finding: recorded, not re-run. A
launch that leaves no result.json and no machine signature is unexplained; two unexplained launches in a row stop the
driver (exit 2).

Preconditions (refused otherwise, exit 5): identity_check.json says the reuse holds; preflight_check.json exists, an arm
it drops is not run, and if compact has the overfit exception its cell copies carry PREFLIGHT: warn.

Resumable: it re-reads cells_wall.tsv. Writes cells_wall.tsv, driver_log.txt and machine_log.tsv next to this file, each
launch's console to logs/<slot>_<arm>_f<f>.log, and a lock file logs/GPU_JOB.lock while it runs (logs/ is git-ignored).
Run (Git Bash, from anywhere): PYTHONIOENCODING=utf-8 python driver.py
"""
import csv
import glob
import json
import os
import statistics
import sys
from datetime import datetime
from pathlib import Path

import yaml

from nt417_machine import KILLED, TIMEOUT, MachineStop, cpu_load, gpu_now, run_watched, wait_gpu_gate

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
PY = "C:/Users/Step/miniforge3/envs/nt/python"
STORE = WT / "runs"
CELLS = STORE / "scenarios" / "nt417_overfit_s2"
SPECS = HERE / "cell_specs"
TSV = HERE / "cells_wall.tsv"
LOG = HERE / "driver_log.txt"
MACHINE = HERE / "machine_log.tsv"
LOGS = HERE / "logs"
LOCK = LOGS / "GPU_JOB.lock"
CAP_S = 180 * 60.0
KILL_S = 45 * 60.0
W0 = {"control": 7.5 * 60, "compact": 8.0 * 60, "train60": 11.5 * 60, "train90": 15.5 * 60}
CORE = [("train90", -8), ("compact", -8), ("compact", -4), ("train90", -4), ("compact", -2), ("train90", -2),
        ("compact", -6), ("train90", -6), ("compact", -5), ("train90", -5), ("compact", -9), ("compact", -10)]
NEW_FOLDS = [-7, -3]
TAIL = [-8, -4, -2, -6, -5, -9, -7, -3]
COLS = ["slot", "arm", "fold", "cell_dir", "start_local", "end_local", "wall_s", "exit", "status", "kind", "retry_of",
        "used_after_s", "wait_s", "cpu_load_before", "commit_gb_before", "c_free_gb_before", "sm_before", "fb_before",
        "pcie_gen", "pcie_width", "commit_gb_peak", "error"]
INFRA = ("MemoryError", "ResourceExhaustedError", "_ArrayMemoryError", "paging file", "Файл подкачки",
         "3221225477", "3221225725", "infrastructure_error", "OOM", "CUDA_ERROR_OUT_OF_MEMORY", "out of memory")
CRASH_CODES = (3221225477, 3221225725, -1073741819, -1073741571)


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


def results(arm, fold):
    return {p: json.load(open(p, encoding="utf-8")) for p in
            glob.glob(str(CELLS / f"*-{arm}__f{fold}__s0-*" / "result.json"))}


def is_infra_text(txt):
    return any(s in txt for s in INFRA)


def is_infra(r):
    return is_infra_text(json.dumps(r.get("error") or "", ensure_ascii=False) +
                         json.dumps(r.get("report") or "", ensure_ascii=False))


def used_s():
    return sum(float(r["wall_s"]) for r in rows())


def w_of(arm):
    walls = [float(r["wall_s"]) for r in rows() if r["status"] == "done" and r["arm"] == arm]
    return statistics.median(walls) if walls else W0[arm]


def cell_state(arm, fold):
    """'done', 'finding' (failed, not the machine), 'lost' (two machine failures), or None (still to run)."""
    rs = results(arm, fold)
    if any(r.get("status") == "done" for r in rs.values()):
        return "done"
    if any(r.get("status") == "failed" and not is_infra(r) for r in rs.values()):
        return "finding"
    machine = [r for r in rows() if r["arm"] == arm and int(r["fold"]) == fold and r["kind"] == "machine"]
    if len(machine) >= 2:
        return "lost"
    return None


def launch(arm, fold, retry_of=""):
    rec = wait_gpu_gate(log)
    load = cpu_load()
    try:
        link = gpu_now()
    except Exception as e:   # noqa: BLE001
        link = {"error": repr(e)}
    before = set(results(arm, fold))
    slot = len(rows()) + 1
    LOGS.mkdir(exist_ok=True)
    console = LOGS / f"{slot}_{arm}_f{fold}.log"
    cmd = [PY, "-m", "neural_trade.cli", "scenario", "run", str(SPECS / f"{arm}_f{fold}.yaml"),
           "--store", str(STORE), "--claim-cells"]
    if retry_of:
        cmd.append("--retry-failed")
    env = dict(os.environ, PYTHONPATH=str(WT / "src"), PYTHONIOENCODING="utf-8")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("NT_PREFLIGHT_CACHE", None)
    start = datetime.now().isoformat(timespec="seconds")
    log(f"slot {slot}: {arm} f{fold} launching (retry_of={retry_of or '-'}), used {used_s() / 60:.1f} min, "
        f"w {w_of(arm) / 60:.1f} min; cpu {load}; {rec}; link {link}")
    code, wall, peak = run_watched(cmd, cwd=WT, env=env, log_path=console, timeout=KILL_S, log=log,
                                   machine_tsv=MACHINE, tag=f"{slot}:{arm}:f{fold}")
    new = sorted(set(results(arm, fold)) - before)
    cell = ";".join(Path(p).parent.name for p in new)
    err = ""
    if code == KILLED:
        status, kind, err = KILLED, "killed", "C: below 5 GB free"
    elif code == TIMEOUT:
        status, kind, err = "timeout", "machine", f"killed after {KILL_S / 60:.0f} minutes"
    elif len(new) == 1:
        r = results(arm, fold)[new[0]]
        status, err = r.get("status"), json.dumps(r.get("error"), ensure_ascii=False)[:300]
        kind = "done" if status == "done" else ("machine" if is_infra(r) else "finding")
    else:
        tail = console.read_text(encoding="utf-8", errors="replace")[-20000:] if console.exists() else ""
        status = "no_result" if not new else "several"
        machine = (code in CRASH_CODES) or is_infra_text(tail)
        kind = "machine" if (machine and not new) else "unexplained"
        err = f"exit {code}; console tail has a machine signature: {is_infra_text(tail)}"
    row = {"slot": slot, "arm": arm, "fold": fold, "cell_dir": cell, "start_local": start,
           "end_local": datetime.now().isoformat(timespec="seconds"), "wall_s": wall, "exit": code,
           "status": status, "kind": kind, "retry_of": retry_of, "wait_s": rec.get("wait_s"),
           "cpu_load_before": load, "commit_gb_before": rec.get("commit_gb"), "c_free_gb_before": rec.get("c_free_gb"),
           "sm_before": rec.get("sm"), "fb_before": rec.get("fb"), "pcie_gen": link.get("pcie_gen"),
           "pcie_width": link.get("pcie_width"), "commit_gb_peak": peak, "error": err}
    row["used_after_s"] = round(used_s() + float(wall), 1)
    append(row)
    log(f"slot {slot}: {arm} f{fold} -> {status} ({kind}) in {wall} s (exit {code}, peak commit {peak} GB); "
        f"used {row['used_after_s'] / 60:.1f} min; {cell}")
    return row


class Stop(Exception):
    def __init__(self, code, why):
        super().__init__(why)
        self.code = code


STATE = {"unexplained_in_row": 0, "dropped": set()}


def run_cell(arm, fold):
    """Launch one cell (and its one re-run after a machine failure). Returns its final state."""
    st = cell_state(arm, fold)
    if st is not None:
        log(f"{arm} f{fold}: already {st}")
        return st
    retry_of = ""
    prior = [r for r in rows() if r["arm"] == arm and int(r["fold"]) == fold and r["kind"] in ("machine",
                                                                                                 "unexplained")]
    for attempt in range(len(prior), 2):
        if used_s() + w_of(arm) > CAP_S:
            log(f"launch rule: used {used_s() / 60:.1f} + w {w_of(arm) / 60:.1f} > 180 min: {arm} f{fold} dropped with "
                f"the later cells of {arm}")
            STATE["dropped"].add(arm)
            return "dropped"
        if prior and not retry_of:
            retry_of = prior[-1]["slot"]
        row = launch(arm, fold, retry_of=retry_of)
        if row["kind"] == "killed":
            raise Stop(4, "C: fell below 5 GB during a launch")
        if row["kind"] in ("done", "finding"):
            STATE["unexplained_in_row"] = 0
            if row["kind"] == "finding":
                log(f"FINDING: {arm} f{fold} failed, not the machine: {row['error']}")
            return row["kind"]
        if row["kind"] == "unexplained":
            STATE["unexplained_in_row"] += 1
            if STATE["unexplained_in_row"] >= 2:
                raise Stop(2, f"two unexplained failures in a row (last: {arm} f{fold}, {row['status']})")
        else:
            STATE["unexplained_in_row"] = 0
        retry_of = str(row["slot"])
        log(f"{arm} f{fold}: {row['status']} ({row['kind']}); " + ("one re-run" if attempt == 0 else
                                                                     "second failure: the fold is lost for this arm"))
    return "lost"


def preconditions():
    ident = HERE / "identity_check.json"
    pre = HERE / "preflight_check.json"
    if not ident.exists() or json.load(open(ident, encoding="utf-8")).get("verdict") != "equal: the reuse holds":
        raise Stop(5, "identity_check.json does not say the reuse holds")
    if not pre.exists():
        raise Stop(5, "preflight_check.json is missing")
    pc = json.load(open(pre, encoding="utf-8"))
    dec = pc.get("decisions") or {}
    if set(dec) != {"train60", "train90", "compact"} or any(d == "machine" for d in dec.values()):
        raise Stop(5, f"preflight_check.json is incomplete: {dec}")
    for arm, d in dec.items():
        if d.startswith("drop"):
            STATE["dropped"].add(arm)
            log(f"preflight: {arm} dropped before any GPU time ({d})")
    warn_wanted = dec.get("compact", "").startswith("overfit_exception")
    for p in SPECS.glob("compact_f*.yaml"):
        mode = (yaml.safe_load(p.read_text(encoding="utf-8"))["variants"]["compact"] or {}).get("PREFLIGHT")
        if (mode == "warn") != warn_wanted:
            raise Stop(5, f"{p.name}: PREFLIGHT {mode!r} does not match the preflight decision {dec.get('compact')!r}")
    return dec


def main():
    LOGS.mkdir(exist_ok=True)
    if LOCK.exists():
        print(f"a lock file exists ({LOCK.read_text(encoding='utf-8')}); refusing to start a second driver")
        return 6
    LOCK.write_text(json.dumps({"pid": os.getpid(), "start": datetime.now().isoformat(timespec="seconds"),
                                "job": "nt417_overfit_s2 GPU screen (one cell at a time)"}), encoding="utf-8")
    try:
        dec = preconditions()
        log(f"driver start: one cell at a time; cap {CAP_S / 60:.0f} summed cell-minutes; used so far "
            f"{used_s() / 60:.1f} min; preflight {dec}; dropped {sorted(STATE['dropped'])}; store {STORE}")
        # 1-2: the core on the stored control folds, then compact on -9 and -10
        for arm, f in CORE:
            if arm in STATE["dropped"]:
                log(f"{arm} f{f}: skipped ({arm} dropped)")
                continue
            run_cell(arm, f)
        # 3: the folds with a new control cell
        for f in NEW_FOLDS:
            arms = [a for a in ("train90", "compact") if a not in STATE["dropped"] and cell_state(a, f) is None]
            if cell_state("control", f) is None:
                if not arms:
                    log(f"fold {f}: no arm cell remains; its control cell is not run")
                    continue
                need = w_of("control") + sum(w_of(a) for a in arms)
                if used_s() + need > CAP_S:
                    log(f"fold {f}: used {used_s() / 60:.1f} + {need / 60:.1f} (control + {arms}) > 180 min: the fold "
                        f"does not start")
                    continue
                log(f"fold {f}: used {used_s() / 60:.1f} + {need / 60:.1f} (control + {arms}) <= 180 min: starts")
                run_cell("control", f)
            if cell_state("control", f) != "done":
                log(f"fold {f}: its control cell is not done ({cell_state('control', f)}); its arm cells are not run")
                continue
            for a in ("train90", "compact"):
                if a in STATE["dropped"]:
                    log(f"{a} f{f}: skipped ({a} dropped)")
                    continue
                run_cell(a, f)
        # 4: the tail
        if "train60" in STATE["dropped"]:
            log("tail: train60 was dropped by the preflight")
        else:
            med = {a: statistics.median(ws) for a in ("train90", "compact")
                   if (ws := [float(r["wall_s"]) for r in rows() if r["status"] == "done" and r["arm"] == a])}
            w60 = statistics.mean(med.values()) if len(med) == 2 else W0["train60"]
            started = any(r["arm"] == "train60" for r in rows())
            if not started and used_s() + 5 * w60 > CAP_S:
                log(f"tail: used {used_s() / 60:.1f} + 5 x {w60 / 60:.1f} > 180 min: train60 does not run")
            else:
                log(f"tail: used {used_s() / 60:.1f} + 5 x {w60 / 60:.1f} <= 180 min: train60 starts")
                for f in TAIL:
                    if "train60" in STATE["dropped"]:
                        break
                    if f in NEW_FOLDS and cell_state("control", f) != "done":
                        log(f"train60 f{f}: skipped (no control cell on fold {f})")
                        continue
                    run_cell("train60", f)
        log(f"driver end: GPU time used {used_s():.0f} s ({used_s() / 60:.1f} summed cell-minutes); dropped "
            f"{sorted(STATE['dropped'])}")
        return 0
    except Stop as s:
        log(f"STOP (exit {s.code}): {s}")
        return s.code
    except MachineStop as e:
        log(f"STOP (exit 4): {e}")
        return 4
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
