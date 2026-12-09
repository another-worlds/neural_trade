"""nt417_overfit_s2: the machine checks shared by identity_check.py, preflight_check.py and driver.py (CPU; no
TensorFlow). The rules are SPEC "GPU budget and stop rule", RUNBOOK "Traps on this machine" and the lead's message of
2026-12-09 (one cell at a time):

- a golden run or a census (TensorFlow on the CPU) starts only below 45 GB of commit charge with C: at least 10 GB free,
  checked twice 60 s apart (`wait_tf_gate`);
- a GPU launch starts only when the GPU is free (nvidia-smi dmon, 10 samples: median sm <= 30%, max fb <= 2000 MB), the
  commit charge is under 55 GB (D-087), C: has at least 10 GB free and no pytest run with -n is on the machine
  (`wait_gpu_gate`); a failed check counts as busy, and the caller waits 60 s;
- below 5 GB free on C: everything stops (`MachineStop`): before a step, and while one runs (`run_watched` kills the
  step's process tree);
- a launch older than its timeout (45 minutes for a GPU cell) is killed (`run_watched` returns 'timeout').

While a step runs, `run_watched` records the commit charge, C:'s free space, the GPU's fb and sm and its PCIe link every
60 s into a TSV (machine_log.tsv for the driver), and returns the step's peak commit charge.
"""
import csv
import ctypes
import shutil
import statistics
import subprocess
import time
from datetime import datetime

import psutil

MAX_COMMIT_TF_GB = 45.0     # a golden run or a census on the CPU
MAX_COMMIT_GPU_GB = 55.0    # a GPU launch (D-087)
MIN_C_GB = 10.0
STOP_C_GB = 5.0
WAIT_S = 60.0
KILLED = "killed_c_low"
TIMEOUT = "timeout"
MACHINE_COLS = ["time_local", "tag", "elapsed_s", "commit_gb", "c_free_gb", "fb_mb", "sm_pct", "pcie_gen",
                "pcie_width"]


class MachineStop(RuntimeError):
    """C: fell below STOP_C_GB: stop and report (the lead's rule)."""


class _Mem(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def commit_gb() -> float:
    """The Windows commit charge in use (GB): the commit limit minus what is left of it."""
    m = _Mem()
    m.dwLength = ctypes.sizeof(_Mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError("GlobalMemoryStatusEx failed")
    return (m.ullTotalPageFile - m.ullAvailPageFile) / 2 ** 30


def c_free_gb() -> float:
    return shutil.disk_usage("C:/").free / 2 ** 30


def cpu_load() -> float:
    try:
        return float(psutil.cpu_percent(interval=3.0))
    except Exception:          # noqa: BLE001
        return float("nan")


def pytest_n_running() -> list:
    """Pids of pytest runs with -n (pytest-xdist) anywhere on the machine (RUNBOOK: a GPU cell launches only while no
    full suite runs; the SPEC refuses any pytest run with -n)."""
    found = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = p.info.get("cmdline") or []
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        low = [str(a).lower() for a in cmd]
        if any("pytest" in a for a in low) and any(a == "-n" or (a.startswith("-n") and a[2:].isdigit()) for a in low):
            found.append(p.info["pid"])
    return found


def gpu_now() -> dict:
    """One nvidia-smi query: fb used (MB), sm use (%), the PCIe link's current generation and width."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,pcie.link.gen.current,"
                          "pcie.link.width.current", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    fb, sm, gen, width = [x.strip() for x in out[0].split(",")]
    return {"fb_mb": float(fb), "sm_pct": float(sm), "pcie_gen": gen, "pcie_width": width}


def gpu_free():
    out = subprocess.run(["nvidia-smi", "dmon", "-s", "um", "-c", "10"], capture_output=True, text=True,
                         timeout=60).stdout
    rows = [ln.split() for ln in out.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    sm = [float(r[1]) for r in rows if len(r) > 7 and r[1] != "-"]
    fb = [float(r[7]) for r in rows if len(r) > 7 and r[7] != "-"]
    if len(sm) < 5 or len(fb) < 5:
        raise RuntimeError(f"nvidia-smi dmon gave {len(rows)} rows")
    return statistics.median(sm) <= 30 and max(fb) <= 2000, statistics.median(sm), max(fb)


def _check(max_commit):
    cg, cf = commit_gb(), c_free_gb()
    if cf < STOP_C_GB:
        raise MachineStop(f"C: has {cf:.2f} GB free, below {STOP_C_GB} GB")
    return cg < max_commit and cf >= MIN_C_GB, {"commit_gb": round(cg, 1), "c_free_gb": round(cf, 1)}


def wait_tf_gate(log) -> dict:
    """Return once two checks WAIT_S apart both pass (commit under 45 GB, C: at least 10 GB free)."""
    n = 0
    while True:
        try:
            ok1, rec1 = _check(MAX_COMMIT_TF_GB)
        except MachineStop:
            raise
        except Exception as e:     # noqa: BLE001  a failed check counts as busy
            ok1, rec1 = False, {"error": repr(e)}
        if ok1:
            time.sleep(WAIT_S)
            try:
                ok2, rec2 = _check(MAX_COMMIT_TF_GB)
            except MachineStop:
                raise
            except Exception as e:  # noqa: BLE001
                ok2, rec2 = False, {"error": repr(e)}
            if ok2:
                if n:
                    log(f"machine free after {n} waits: {rec1} then {rec2}")
                return {"first": rec1, "second": rec2}
            rec1 = rec2
        if n % 10 == 0:
            log(f"machine busy for TensorFlow work, waiting: {rec1}")
        n += 1
        time.sleep(WAIT_S)


def wait_gpu_gate(log) -> dict:
    """Return once one check passes: the GPU free, commit under 55 GB, C: at least 10 GB free, no pytest -n. The
    waits are counted in the returned record (they are not GPU time)."""
    n = 0
    t0 = time.time()
    while True:
        try:
            ok, rec = _check(MAX_COMMIT_GPU_GB)
            g_ok, sm, fb = gpu_free()
            busy_pytest = pytest_n_running()
            rec.update({"sm": sm, "fb": fb, "pytest_n": busy_pytest})
            ok = ok and g_ok and not busy_pytest
        except MachineStop:
            raise
        except Exception as e:     # noqa: BLE001  a failed check counts as busy
            ok, rec = False, {"error": repr(e)}
        if ok:
            if n:
                log(f"machine free after {n} waits ({time.time() - t0:.0f} s): {rec}")
            rec["waits"] = n
            rec["wait_s"] = round(time.time() - t0, 1)
            return rec
        if n % 10 == 0:
            log(f"machine busy, waiting: {rec}")
        n += 1
        time.sleep(WAIT_S)


def kill_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    procs = parent.children(recursive=True) + [parent]
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=30)


def _machine_row(tsv, tag, elapsed):
    row = {"time_local": datetime.now().isoformat(timespec="seconds"), "tag": tag, "elapsed_s": round(elapsed, 1)}
    try:
        row["commit_gb"] = round(commit_gb(), 2)
        row["c_free_gb"] = round(c_free_gb(), 2)
    except Exception:          # noqa: BLE001
        pass
    try:
        row.update(gpu_now())
    except Exception:          # noqa: BLE001
        pass
    if tsv is not None:
        new = not tsv.exists()
        with open(tsv, "a", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=MACHINE_COLS, delimiter="\t", lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in MACHINE_COLS})
    return row


def run_watched(cmd, *, cwd, env, log_path, timeout, log, poll_s=15.0, machine_tsv=None, tag="", every_s=60.0):
    """Run ``cmd`` with its console in ``log_path`` (appended); watch C: every ``poll_s`` seconds and write a machine row
    every ``every_s`` seconds (if ``machine_tsv``). Returns (exit code, or KILLED or TIMEOUT; wall seconds; the peak
    commit charge in GB seen). Below STOP_C_GB on C: the process tree is killed and KILLED is returned: the caller
    records the step, then stops. Past ``timeout`` seconds the tree is killed and TIMEOUT is returned."""
    t0 = time.time()
    peak = commit_gb()
    last_row = -every_s
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"\n===== {time.strftime('%Y-%m-%dT%H:%M:%S')} {' '.join(str(c) for c in cmd)}\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=fh, stderr=subprocess.STDOUT)
        while True:
            try:
                code = proc.wait(timeout=poll_s)
                if machine_tsv is not None:
                    _machine_row(machine_tsv, tag + ":end", time.time() - t0)
                return code, round(time.time() - t0, 1), round(peak, 2)
            except subprocess.TimeoutExpired:
                pass
            el = time.time() - t0
            try:
                cf = c_free_gb()
                peak = max(peak, commit_gb())
            except Exception:      # noqa: BLE001
                cf = float("inf")
            if machine_tsv is not None and el - last_row >= every_s:
                _machine_row(machine_tsv, tag, el)
                last_row = el
            if cf < STOP_C_GB:
                kill_tree(proc.pid)
                log(f"C: has {cf:.2f} GB free: killed the step (pid {proc.pid}) after {el:.0f} s")
                return KILLED, round(time.time() - t0, 1), round(peak, 2)
            if el > timeout:
                kill_tree(proc.pid)
                log(f"the step (pid {proc.pid}) ran past {timeout:.0f} s: killed")
                return TIMEOUT, round(time.time() - t0, 1), round(peak, 2)
