"""NT-440: the peak commit charge of each kind of preflight subprocess, one at a time, on a config (default: the
reference, configs/default.yaml). Each job is the command ``_run_census`` starts; its peak private commit
(``PeakPagefileUsage``) is read from psutil every 0.1 s until it exits, and the machine's commit charge
(``GetPerformanceInfo``) before it and at its highest during it. GiB throughout (2**30 bytes), as the gate reads them.

Usage: python measure_sizes.py <checkout> [config.yaml] [job ...]
  jobs: maths_a maths_b census:I:K (default: maths_a maths_b census:0:5 census:1:5 census:0:2 census:0:1)
"""
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

import psutil

tree = Path(sys.argv[1]).resolve()
cfg_yaml = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].endswith(".yaml") else tree / "configs" / "default.yaml"
wanted = [a for a in sys.argv[2:] if not a.endswith(".yaml")] or [
    "maths_a", "maths_b", "census:0:5", "census:1:5", "census:0:2", "census:0:1"]
sys.path.insert(0, str(tree / "src"))
import neural_trade  # noqa: E402,F401
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.training import preflight_maths as pm  # noqa: E402

psapi = ctypes.WinDLL("psapi", use_last_error=True)
GiB = 2 ** 30


class PI(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
        "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable", "SystemCache",
        "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")] + [(n, wintypes.DWORD) for n in (
            "HandleCount", "ProcessCount", "ThreadCount")]


def commit():
    pi = PI()
    pi.cb = ctypes.sizeof(PI)
    psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb)
    return pi.CommitTotal * pi.PageSize / GiB, pi.CommitLimit * pi.PageSize / GiB


cfg = Config.from_yaml(cfg_yaml)
tmp = Path(tempfile.mkdtemp(prefix="nt440_sizes_", dir="D:/Разобрать/nt/nt_scratch_1223/nt-380"))
cfg_path = tmp / "config.json"
cfg_path.write_text(json.dumps(cfg.to_dict(), default=str), encoding="utf-8")
thr = pm.load_thresholds()
steps = int((thr or {}).get("overfit", {}).get("steps", pm.DEFAULT_STEPS))
env = dict(os.environ, PYTHONPATH=str(tree / "src"), CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="2",
           PYTHONIOENCODING="utf-8")
env.pop("NT_PREFLIGHT_CENSUS", None)
print(f"config {cfg_yaml}; head {os.popen(f'git -C {tree} rev-parse HEAD').read().strip()}; overfit steps {steps}",
      flush=True)
for job in wanted:
    out = tmp / f"{job.replace(':', '_')}.json"
    if job == "maths_a":
        args = ["--maths-json", str(cfg_path), str(out), "--parts", "terms", "units", "gradient"]
    elif job == "maths_b":
        args = ["--maths-json", str(cfg_path), str(out), "--parts", "overfit", "--steps", str(steps)]
    else:
        _, i, k = job.split(":")
        args = ["--census-json", str(cfg_path), str(out), "--shard", i, k]
    before, limit = commit()
    t0 = time.perf_counter()
    with open(tmp / f"{job.replace(':', '_')}.err", "w", encoding="utf-8") as err:
        proc = psutil.Popen([sys.executable, "-m", "neural_trade.training.preflight", *args], env=env, cwd=str(tree),
                            stdout=subprocess.DEVNULL, stderr=err)
        peak_private, high = 0, before
        while proc.poll() is None:
            try:
                mi = proc.memory_info()
                peak_private = max(peak_private, getattr(mi, "peak_pagefile", 0), getattr(mi, "private", 0))
            except psutil.Error:
                pass
            high = max(high, commit()[0])
            time.sleep(0.1)
    wall = time.perf_counter() - t0
    knobs = ""
    if out.exists() and job.startswith("census"):
        knobs = f", {json.loads(out.read_text(encoding='utf-8'))['knobs']} knobs"
    print(f"{time.strftime('%H:%M:%S')} {job:12s} exit {proc.returncode} {wall:6.1f} s{knobs}: peak private commit "
          f"{peak_private / GiB:.2f} GiB; machine commit {before:.1f} -> at most {high:.1f} of {limit:.1f} GiB "
          f"(+{high - before:.2f})", flush=True)
