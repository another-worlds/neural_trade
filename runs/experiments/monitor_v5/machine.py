"""monitor_v5 (NT-356): the machine checks of SPEC "GPU budget and the machine" (CPU; no TensorFlow). Adapted from
runs/experiments/nt408_arm_lr_s2/nt408_machine.py.

- A launch of n cells waits until: the GPU is free (nvidia-smi dmon, 10 samples: median sm <= 30%, max fb <= 2000 MB);
  the commit charge now plus 19 GB per cell is at most 74 GB (55 GB for one cell, the lead's gate of D-087; 36 GB for a
  pair); C: has at least 10 GB free; and, while a `pytest ... -n` run is on the machine, n is 1. `allowed_cells` returns
  how many of the n cells may launch now (0, 1 or n); a failed check counts as busy.
- Below 5 GB free on C: everything stops (`MachineStop`): before a launch, and while cells run (`watch` kills them).
"""
import ctypes
import shutil
import statistics
import subprocess
import time

import psutil

GB_PER_CELL = 19.0
MAX_COMMIT_AFTER_GB = 74.0
MIN_C_GB = 10.0
STOP_C_GB = 5.0
WAIT_S = 60.0
KILLED = "killed_c_low"
TIMEOUT = "timeout"


class MachineStop(RuntimeError):
    """C: fell below STOP_C_GB: stop and report (RUNBOOK "Traps on this machine")."""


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
    """Pids of pytest runs with -n (pytest-xdist) anywhere on the machine."""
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


def gpu_free():
    out = subprocess.run(["nvidia-smi", "dmon", "-s", "um", "-c", "10"], capture_output=True, text=True,
                         timeout=60).stdout
    rows = [ln.split() for ln in out.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    sm = [float(r[1]) for r in rows if len(r) > 7 and r[1] != "-"]
    fb = [float(r[7]) for r in rows if len(r) > 7 and r[7] != "-"]
    if len(sm) < 5 or len(fb) < 5:
        raise RuntimeError(f"nvidia-smi dmon gave {len(rows)} rows")
    return statistics.median(sm) <= 30 and max(fb) <= 2000, statistics.median(sm), max(fb)


def check_c() -> float:
    cf = c_free_gb()
    if cf < STOP_C_GB:
        raise MachineStop(f"C: has {cf:.2f} GB free, below {STOP_C_GB} GB")
    return cf


def allowed_cells(n: int):
    """(k, record): how many of n cells may launch now (0, 1 or n) under the gates above."""
    cf = check_c()
    cg = commit_gb()
    pyt = pytest_n_running()
    g_ok, sm, fb = gpu_free()
    rec = {"commit_gb": round(cg, 1), "c_free_gb": round(cf, 1), "sm": sm, "fb": fb, "pytest_n": pyt}
    if not g_ok or cf < MIN_C_GB:
        return 0, rec
    for k in ((n, 1) if n > 1 else (1,)):
        if cg + GB_PER_CELL * k <= MAX_COMMIT_AFTER_GB and (k == 1 or not pyt):
            return k, rec
    return 0, rec


def wait_for(n: int, log, *, max_wait_s=None, min_k: int = 1):
    """Block until at least min_k of n cells may launch; returns (k, record). With max_wait_s, returns (0, record) after
    that long without a launch of min_k cells. A failed check counts as busy; MachineStop propagates."""
    t0 = time.time()
    i = 0
    while True:
        try:
            k, rec = allowed_cells(n)
        except MachineStop:
            raise
        except Exception as e:     # noqa: BLE001
            k, rec = 0, {"error": repr(e)}
        if k >= min_k:
            if i:
                log(f"machine free after {i} waits: {rec}")
            return k, rec
        if max_wait_s is not None and time.time() - t0 > max_wait_s:
            return 0, rec
        if i % 10 == 0:
            log(f"machine busy for {n} cell(s) (need {min_k}), waiting: {rec}")
        i += 1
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


def watch(procs: dict, *, timeout_s: float, log, poll_s: float = 15.0) -> dict:
    """Wait for every process in ``procs`` ({key: (Popen, t0)}); read C: every poll_s. Returns {key: (code, wall_s)};
    code is the exit code, TIMEOUT, or KILLED (C: below STOP_C_GB: every process tree is killed, the caller stops)."""
    out = {}
    while len(out) < len(procs):
        for key, (p, t0) in procs.items():
            if key in out:
                continue
            code = p.poll()
            if code is not None:
                out[key] = (code, round(time.time() - t0, 1))
            elif time.time() - t0 > timeout_s:
                kill_tree(p.pid)
                out[key] = (TIMEOUT, round(time.time() - t0, 1))
                log(f"{key}: timeout after {timeout_s:.0f} s, killed")
        if len(out) == len(procs):
            break
        try:
            cf = c_free_gb()
        except Exception:          # noqa: BLE001
            cf = float("inf")
        if cf < STOP_C_GB:
            for key, (p, t0) in procs.items():
                if key not in out:
                    kill_tree(p.pid)
                    out[key] = (KILLED, round(time.time() - t0, 1))
            log(f"C: has {cf:.2f} GB free: killed every running cell")
            break
        time.sleep(poll_s)
    return out
