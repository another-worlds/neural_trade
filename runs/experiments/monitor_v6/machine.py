"""monitor_v6 (NT-421): the machine checks of SPEC.md "GPU budget and the machine" (CPU; no TensorFlow). Adapted from
runs/experiments/monitor_v5/machine.py (NT-356), for one cell at a time.

A launch waits until all of these hold (a failed check counts as busy):
- the GPU is free: no process of the `nt` environment holds the card (`nvidia-smi --query-compute-apps`), and
  `nvidia-smi dmon -s um -c 10` gives a median sm of at most 30% and an fb of at most 2,000 MB;
- the commit charge is under 55 GB (D-087's launch line; one cell needs about 19 GB);
- C: has at least 10 GB free;
- no full `pytest -n` suite runs on the machine. A targeted run (`pytest <test file or node> -n 2`) does not block
  (NT-428's reading): a pytest process blocks when it has `-n N` with N >= 4, or `-n` and no test file or node argument.
Below 5 GB free on C: everything stops (`MachineStop`): before a launch, and while a cell runs (`watch` kills it).
"""
import ctypes
import shutil
import statistics
import subprocess
import time

import psutil

MAX_COMMIT_GB = 55.0
MIN_C_GB = 10.0
STOP_C_GB = 5.0
WAIT_S = 60.0
KILLED = "killed_c_low"
TIMEOUT = "timeout"
NT_PY = "miniforge3\\envs\\nt\\python"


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


def _is_test_path(a: str) -> bool:
    low = a.replace("\\", "/").lower()
    return "::" in low or low.endswith(".py")


def full_pytest_running() -> list:
    """Pids of full `pytest -n` suites on the machine (see the module docstring); a targeted `-n 2` run is not one."""
    found = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = [str(a) for a in (p.info.get("cmdline") or [])]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        low = [a.lower() for a in cmd]
        if not any("pytest" in a for a in low):
            continue
        n = None
        for i, a in enumerate(low):
            if a == "-n" and i + 1 < len(low):
                n = low[i + 1]
            elif a.startswith("-n") and a[2:].isdigit():
                n = a[2:]
            elif a.startswith("--numprocesses"):
                n = a.split("=", 1)[1] if "=" in a else (low[i + 1] if i + 1 < len(low) else "auto")
        if n is None:
            continue
        workers = int(n) if n.isdigit() else 99          # "auto" and "logical" count as a full suite
        if workers >= 4 or not any(_is_test_path(a) for a in cmd):
            found.append(p.info["pid"])
    return found


def nt_gpu_processes() -> list:
    """(pid, name) of the `nt` environment's processes that hold the GPU (nvidia-smi's compute apps)."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=60).stdout
    found = []
    for ln in out.splitlines():
        parts = [x.strip() for x in ln.split(",", 1)]
        if len(parts) == 2 and NT_PY in parts[1].lower().replace("/", "\\"):
            found.append((int(parts[0]), parts[1]))
    return found


def gpu_free():
    out = subprocess.run(["nvidia-smi", "dmon", "-s", "um", "-c", "10"], capture_output=True, text=True,
                         timeout=60).stdout
    rows = [ln.split() for ln in out.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    sm = [float(r[1]) for r in rows if len(r) > 7 and r[1] != "-"]
    fb = [float(r[7]) for r in rows if len(r) > 7 and r[7] != "-"]
    if len(sm) < 5 or len(fb) < 5:
        raise RuntimeError(f"nvidia-smi dmon gave {len(rows)} rows")
    nt = nt_gpu_processes()
    return statistics.median(sm) <= 30 and max(fb) <= 2000 and not nt, statistics.median(sm), max(fb), nt


def check_c() -> float:
    cf = c_free_gb()
    if cf < STOP_C_GB:
        raise MachineStop(f"C: has {cf:.2f} GB free, below {STOP_C_GB} GB")
    return cf


def can_launch():
    """(ok, record) for one cell now, under the gates above."""
    cf = check_c()
    cg = commit_gb()
    pyt = full_pytest_running()
    g_ok, sm, fb, nt = gpu_free()
    rec = {"commit_gb": round(cg, 1), "c_free_gb": round(cf, 1), "sm": sm, "fb": fb, "nt_gpu": nt, "pytest_full": pyt}
    ok = g_ok and cf >= MIN_C_GB and cg < MAX_COMMIT_GB and not pyt
    return ok, rec


def wait_for(log, *, deadline=None):
    """Block until one cell may launch; returns (True, record), or (False, record) once time.time() passes
    ``deadline``. A failed check counts as busy; MachineStop propagates."""
    i = 0
    while True:
        try:
            ok, rec = can_launch()
        except MachineStop:
            raise
        except Exception as e:     # noqa: BLE001
            ok, rec = False, {"error": repr(e)}
        if ok:
            if i:
                log(f"machine free after {i} waits: {rec}")
            return True, rec
        if deadline is not None and time.time() > deadline:
            return False, rec
        if i % 5 == 0:
            log(f"machine busy, waiting: {rec}")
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


def watch(p, t0: float, *, timeout_s: float, log, poll_s: float = 15.0):
    """Wait for the process ``p`` (started at t0); read C: every poll_s. Returns (code, wall_s); code is the exit code,
    TIMEOUT, or KILLED (C: below STOP_C_GB: the process tree is killed, the caller stops)."""
    while True:
        code = p.poll()
        if code is not None:
            return code, round(time.time() - t0, 1)
        if time.time() - t0 > timeout_s:
            kill_tree(p.pid)
            log(f"timeout after {timeout_s:.0f} s, killed")
            return TIMEOUT, round(time.time() - t0, 1)
        try:
            cf = c_free_gb()
        except Exception:          # noqa: BLE001
            cf = float("inf")
        if cf < STOP_C_GB:
            kill_tree(p.pid)
            log(f"C: has {cf:.2f} GB free: killed the running cell")
            return KILLED, round(time.time() - t0, 1)
        time.sleep(poll_s)
