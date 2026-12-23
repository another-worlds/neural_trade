"""hyp_night_v1: the night's GPU queue. One GPU process at a time; the queue file may grow while it runs.

queue.jsonl, one job per line: {"id", "study", "est_min", "timeout_min", and either "spec" (a scenario YAML of ONE cell,
run by `neural-trade scenario run <spec> --store <worktree>/runs --claim-cells`) or "cmd" (a list, run as it is; "{PY}"
stands for the interpreter)}. Optional: "wt" (another worktree whose src/ the job uses), "max_commit" (the commit charge
in GB below which the job may start: 55 for a project cell, which takes about 20 GB; more for a job that takes less),
"retry": true (the cell has a killed attempt in the run store).
Jobs run in file order, but a light job passes a heavy one that waits for memory; a job with a finished row in
queue_log.tsv is skipped. A machine failure is re-run once.

Before every job: the GPU free by dmon, commit charge under the job's limit, room on C: (at least 7 GB free, and 12 GB together with
what the page file has grown above 16 GB: from 06:41 on it kept 3 GB, and free space alone would have said "busy" for good), no full pytest
suite, and no `suite_window.lock` or `GPU_TIMING.lock` in D:/Разобрать/nt (the other session's windows, D-089).
While a job waits for memory, `gpu_cell.wait` there keeps the other session's agents from starting anything new.
While a job runs, `gpu_cell.lock` there holds this driver's pid, the job and its start; it is removed afterwards, also on
failure. Below 5 GB free on C: the job is killed; the driver waits until the start limits hold again (at most 8 kills).
"resumable": true marks a job that continues where it was stopped, so a kill costs little and it may be started 8 times.
Study caps (GPU minutes, caps.json): a job that would pass its study's cap is skipped and logged.
Stops when the file `STOP` exists next to it (after the running job), or when the queue is empty and `END` exists.
Run: PYTHONIOENCODING=utf-8 python gpu_queue.py
"""
import csv
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
sys.path.insert(0, str(WT / "runs/experiments/nt417_overfit_s2"))
from nt417_machine import (KILLED, MAX_COMMIT_GPU_GB, TIMEOUT, MachineStop, _check, cpu_load, gpu_free,  # noqa: E402
                           gpu_now, run_watched)

import psutil  # noqa: E402

PY = "C:/Users/Step/miniforge3/envs/nt/python"
ROOT = WT.parent
LOCK, FOREIGN = ROOT / "gpu_cell.lock", [ROOT / "suite_window.lock", ROOT / "GPU_TIMING.lock"]
WAIT = ROOT / "gpu_cell.wait"    # while it exists (under 20 minutes old) the other session's agents start nothing new
QUEUE, CAPS, TSV = HERE / "queue.jsonl", HERE / "caps.json", HERE / "queue_log.tsv"
LOG, MACHINE, LOGS = HERE / "queue_driver.log", HERE / "machine_log.tsv", HERE / "logs"
COLS = ["n", "id", "study", "start_local", "end_local", "wall_s", "exit", "status", "wait_s", "cpu_before", "commit_before",
        "c_free_before", "pcie_gen", "pcie_width", "commit_peak", "console", "error"]
MAX_KILLS = 8
INFRA = ("MemoryError", "ResourceExhaustedError", "paging file", "Файл подкачки", "3221225477", "CUDA_ERROR_OUT_OF_MEMORY",
         "out of memory", "infrastructure_error")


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


def jobs():
    out = []
    if QUEUE.exists():
        for ln in QUEUE.read_text(encoding="utf-8").splitlines():
            if ln.strip() and not ln.lstrip().startswith("#"):
                out.append(json.loads(ln))
    return out


def pending(skipped):
    done = {}
    for r in rows():
        done.setdefault(r["id"], []).append(r["status"])
    out = []
    for j in jobs():
        st = done.get(j["id"], [])
        if not (j["id"] in skipped or "done" in st or "failed" in st or st.count("machine") >= (8 if j.get("resumable") else 2)):
            out.append(j)
    return out


def full_suite_running():
    """Pids of FULL pytest suites (-n without a test file): targeted runs may share the machine with a cell."""
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = [str(a) for a in (p.info.get("cmdline") or [])]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if any(a.lower().endswith("pytest") or "pytest" == a.lower() for a in cmd) and any(a.startswith("-n") for a in cmd):
            if not any(".py" in a and "test" in a.lower() for a in cmd) and not any("not tf" in a for a in cmd):
                out.append(p.info["pid"])       # a run without the TensorFlow tests is light: the memory limits cover it
    return out


def room():
    """(enough room on C: for the page file?, its free space, what the page file has grown above 16 GB), in GB."""
    free, grown = shutil.disk_usage("C:/").free / 2 ** 30, max(0.0, psutil.swap_memory().total / 2 ** 30 - 16.0)
    return free >= 7.0 and free + grown >= 12.0, round(free, 1), round(grown, 1)


def look():
    """(record, may a GPU job start at all?): the GPU free, no full suite, no foreign lock, room on C:."""
    try:
        rec = _check(1e9)[1]
        ok, _, rec["page_file_grown_gb"] = room()
        g_ok, sm, fb = gpu_free()
        suites, locks = full_suite_running(), [p.name for p in FOREIGN if p.exists()]
        rec.update(sm=sm, fb=fb, suites=suites, locks=locks)
        return rec, bool(ok and g_ok and not suites and not locks)
    except MachineStop as e:    # C: is nearly full through somebody else's memory: wait, no job of ours runs now
        return {"commit_gb": 1e9, "stop": str(e)}, False
    except Exception as e:      # noqa: BLE001  a failed check counts as busy
        return {"error": repr(e)}, False


def limit(job):
    return float(job.get("max_commit", MAX_COMMIT_GPU_GB))


def choose(skipped):
    """The first job in file order whose memory limit holds now; waits while none does. None when nothing is left."""
    t0, n = time.time(), 0
    while True:
        todo = pending(skipped)
        if not todo or (HERE / "STOP").exists():
            return None, {}
        rec, free = look()
        fit = [j for j in todo if rec.get("commit_gb", 1e9) < limit(j)] if free else []
        if fit:
            rec["wait_s"] = round(time.time() - t0, 1)
            return fit[0], rec
        if n % 10 == 0:
            log(f"busy, waiting ({len(todo)} jobs): {rec}")
        if not any(p.exists() for p in FOREIGN):
            WAIT.write_text(f"pid={os.getpid()}\n", encoding="utf-8")
        n += 1
        time.sleep(10)


def used_min(study):
    return sum(float(r["wall_s"]) for r in rows() if r["study"] == study) / 60.0


def hold_lock(job):
    """The two locks exclude each other: write ours, then look for theirs once more."""
    while True:
        while any(p.exists() for p in FOREIGN):
            time.sleep(10)
        LOCK.write_text(f"pid={os.getpid()}\njob={job['id']}\nstart={datetime.now().isoformat(timespec='seconds')}\n",
                        encoding="utf-8")
        WAIT.unlink(missing_ok=True)
        time.sleep(1.0)
        if not any(p.exists() for p in FOREIGN):
            return
        LOCK.unlink(missing_ok=True)


def run(job, rec):
    n = len(rows()) + 1
    LOGS.mkdir(exist_ok=True)
    console = LOGS / f"{n:03d}_{job['id']}.log"
    wt = Path(job.get("wt", WT))
    if "spec" in job:
        cmd = [PY, "-m", "neural_trade.cli", "scenario", "run", job["spec"], "--store", str(WT / "runs"), "--claim-cells"]
        if job.get("retry") or any(r["id"] == job["id"] for r in rows()):
            cmd.append("--retry-failed")
    else:
        cmd = [c.replace("{PY}", PY) for c in job["cmd"]]
    env = dict(os.environ, PYTHONPATH=str(wt / "src"), PYTHONIOENCODING="utf-8", NT_PREFLIGHT_WORKERS="1")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    hold_lock(job)
    try:
        load, link = cpu_load(), {}
        try:
            link = gpu_now()
        except Exception as e:      # noqa: BLE001
            link = {"error": repr(e)}
        start = datetime.now()
        log(f"#{n} {job['id']} ({job['study']}, used {used_min(job['study']):.0f} min) start; cpu {load}; {rec}; {link}")
        code, wall, peak = run_watched(cmd, cwd=wt, env=env, log_path=console, log=log, machine_tsv=MACHINE,
                                       timeout=60.0 * float(job.get("timeout_min", 45)), tag=f"{n}:{job['id']}")
    finally:
        LOCK.unlink(missing_ok=True)
    tail = console.read_text(encoding="utf-8", errors="replace")[-20000:] if console.exists() else ""
    if code == 0:
        status, err = "done", ""
    elif code == KILLED:
        status, err = "machine", "C: below 5 GB free"
    elif code == TIMEOUT:
        status, err = "failed", "timeout"
    else:
        status = "machine" if any(s in tail for s in INFRA) else "failed"
        err = tail.strip().splitlines()[-1][:300] if tail.strip() else f"exit {code}"
    append(dict(n=n, id=job["id"], study=job["study"], start_local=start.isoformat(timespec="seconds"),
                end_local=datetime.now().isoformat(timespec="seconds"), wall_s=wall, exit=code, status=status,
                wait_s=rec.get("wait_s"), cpu_before=load, commit_before=rec.get("commit_gb"),
                c_free_before=rec.get("c_free_gb"), pcie_gen=link.get("pcie_gen"), pcie_width=link.get("pcie_width"),
                commit_peak=peak, console=console.name, error=err))
    log(f"#{n} {job['id']} -> {status} in {wall / 60:.1f} min (exit {code}, peak commit {peak} GB) {err}")
    return code != KILLED


def main():
    WAIT.unlink(missing_ok=True)
    skipped, idle, kills = set(), False, 0
    log(f"queue driver up, pid {os.getpid()}")
    while True:
        if (HERE / "STOP").exists():
            log("STOP file: leaving")
            WAIT.unlink(missing_ok=True)
            return 0
        caps = json.loads(CAPS.read_text(encoding="utf-8")) if CAPS.exists() else {}
        for j in pending(skipped):
            cap = caps.get(j["study"], 180.0)
            if used_min(j["study"]) + float(j.get("est_min", 7)) > cap:
                log(f"{j['id']}: study {j['study']} would pass its cap of {cap:.0f} min ({used_min(j['study']):.0f} used): skipped")
                skipped.add(j["id"])
        if not pending(skipped):
            WAIT.unlink(missing_ok=True)
            if (HERE / "END").exists():
                log("queue empty and END exists: leaving")
                return 0
            if not idle:
                log("queue empty: waiting for new jobs")
            idle = True
            time.sleep(10)
            continue
        idle = False
        try:
            job, rec = choose(skipped)
            if job is not None and not run(job, rec):
                kills += 1
                if kills >= MAX_KILLS:
                    log(f"{kills} jobs killed for memory: leaving")
                    return 4
                time.sleep(60)
        except MachineStop as e:
            log(f"machine stop: {e}")
            return 4


if __name__ == "__main__":
    sys.exit(main())
