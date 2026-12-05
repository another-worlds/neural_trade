"""NT-415 driver: interleaved timing runs A B C A B C (each a fresh process), one at a time.

Before each launch, twice 60 s apart: system CPU below 15%, GPU memory.used under 2000 MB with no compute process,
commit charge under 45 GB, C: at least 10 GB free, no `pytest ... -n` process; otherwise wait and re-check.
During each run nvidia-smi samples the GPU every 2 s into gpu_<run>.csv. Stops if C: falls below 5 GB, or if the GPU
time used (sum of the runs' walls) plus the median run wall would pass 60 minutes.

Run (Git Bash): PYTHONIOENCODING=utf-8 python driver.py [ORDER]   (ORDER default "ABCABC")
Writes runs.tsv, driver_log.txt, timing_<run>.json, gpu_<run>.csv and logs/<run>.log next to this file.
"""
import ctypes
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
PY = "C:/Users/Step/miniforge3/envs/nt/python"
WT = {"A": Path("D:/Разобрать/nt/nt_exp_415"), "B": Path("D:/Разобрать/nt/nt_exp_415"),
      "C": Path("D:/Разобрать/nt/nt_exp_415_old"), "D": Path("D:/Разобрать/nt/nt_exp_415")}
ORDER = sys.argv[1] if len(sys.argv) > 1 else "ABCABC"
CAP_S = 3600.0
TSV = HERE / "runs.tsv"
LOG = HERE / "driver_log.txt"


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
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return (m.ullTotalPageFile - m.ullAvailPageFile) / 2 ** 30


def c_free_gb():
    return shutil.disk_usage("C:/").free / 2 ** 30


def gpu_state():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=30).stdout.strip().split(",")
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                           "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    # WDDM lists every graphics client here; a compute job of ours or another session's is a python process
    py = [ln for ln in apps.splitlines() if "python" in ln.lower()]
    return float(q[0]), float(q[1]), "; ".join(py)


def pytest_running():
    for p in psutil.process_iter(["cmdline"]):
        try:
            cl = " ".join(p.info["cmdline"] or [])
        except Exception:   # noqa: BLE001
            continue
        if "pytest" in cl and " -n" in cl:
            return True
    return False


def check():
    cpu = psutil.cpu_percent(interval=5.0)
    mem, util, apps = gpu_state()
    rec = {"cpu": cpu, "gpu_mem_mb": mem, "gpu_util": util, "compute_apps": apps, "commit_gb": round(commit_gb(), 1),
           "c_free_gb": round(c_free_gb(), 1), "pytest_n": pytest_running()}
    ok = cpu < 15 and mem < 2000 and not apps and rec["commit_gb"] < 45 and rec["c_free_gb"] >= 10 \
        and not rec["pytest_n"]
    return ok, rec


def wait_quiet():
    n = 0
    while True:
        ok1, r1 = check()
        if ok1:
            time.sleep(60)
            ok2, r2 = check()
            if ok2:
                return r1, r2
        if n % 5 == 0:
            log(f"machine not quiet, waiting: {r1}")
        n += 1
        time.sleep(30)


def done_runs():
    if not TSV.exists():
        return []
    return [ln.split("\t") for ln in TSV.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]


def main():
    (HERE / "logs").mkdir(exist_ok=True)
    if not TSV.exists():
        TSV.write_text("run\tarm\tstart\tend\twall_s\texit\tcpu1\tcpu2\tcommit_gb\tc_free_gb\tcpu_during_mean\n",
                       encoding="utf-8")
    counts = {}
    for i, arm in enumerate(ORDER):
        counts[arm] = counts.get(arm, 0) + 1
        run = f"{arm}{counts[arm]}"
        if any(r[0] == run for r in done_runs()):
            continue
        walls = [float(r[4]) for r in done_runs()]
        used = sum(walls)
        m = statistics.median(walls) if walls else 420.0
        if used + m > CAP_S:
            log(f"budget: used {used:.0f} s + median {m:.0f} s > {CAP_S:.0f} s; stop before {run}")
            break
        r1, r2 = wait_quiet()
        log(f"{run}: quiet {r1} / {r2}")
        wt = WT[arm]
        store = HERE / "stores" / run
        cmd = [PY, str(HERE / "timed_cli.py"), str(HERE / f"timing_{run}.json"), "scenario", "run",
               str(HERE / "specs" / f"{arm}.yaml"), "--store", str(store)]
        env = dict(os.environ, PYTHONPATH=str(wt / "src"), PYTHONIOENCODING="utf-8")
        env.pop("CUDA_VISIBLE_DEVICES", None)
        smi_fh = open(HERE / f"gpu_{run}.csv", "w", encoding="utf-8")
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,pstate,"
                                "temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.active",
                                "--format=csv", "-l", "2"], stdout=smi_fh, stderr=subprocess.STDOUT)
        cpus = []
        t0, start = time.time(), datetime.now().isoformat(timespec="seconds")
        with open(HERE / "logs" / f"{run}.log", "w", encoding="utf-8") as fh:
            p = subprocess.Popen(cmd, cwd=str(wt), env=env, stdout=fh, stderr=subprocess.STDOUT)
            low_disk = False
            while p.poll() is None:
                cpus.append(psutil.cpu_percent(interval=5.0))
                if c_free_gb() < 5:
                    log(f"{run}: C: below 5 GB, killing the run")
                    p.kill()
                    low_disk = True
                if time.time() - t0 > 1800:
                    log(f"{run}: over 30 min, killing")
                    p.kill()
            code = p.returncode
        smi.terminate()
        smi_fh.close()
        wall = round(time.time() - t0, 1)
        with open(TSV, "a", encoding="utf-8") as fh:
            fh.write(f"{run}\t{arm}\t{start}\t{datetime.now().isoformat(timespec='seconds')}\t{wall}\t{code}\t"
                     f"{r1['cpu']}\t{r2['cpu']}\t{r2['commit_gb']}\t{r2['c_free_gb']}\t"
                     f"{round(statistics.mean(cpus), 1) if cpus else ''}\n")
        log(f"{run}: exit {code} in {wall} s")
        if low_disk:
            return 2
        if code != 0:
            log(f"{run} failed; stop for a look")
            return 1
    log(f"driver end: GPU time used {sum(float(r[4]) for r in done_runs()):.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
