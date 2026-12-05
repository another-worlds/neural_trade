"""lr_range_v2's measurement driver (NT-329 criteria 1 and 3; runs/experiments/lr_range_v2/SPEC.md section 6).

It runs the RUNBOOK's commands ("LR range test", "The measurement of today's defaults") one at a time and adds nothing
to them. Before each command it waits for the machine checks of RUNBOOK "GPU rules" and of the lead's brief:

- the GPU free: over 10 one-second samples of ``nvidia-smi dmon -s um``, fb at most 2000 MB and the median sm at most
  30%;
- the commit charge below 45 GB; C: at least 10 GB free; D: at least 5 GB free;
- the system CPU below 15% over 5 s, waited for without a time-out (a timing needs a quiet CPU, NT-336).

It then records, as one JSON line in ``driver_timing.jsonl``:

- the command, its wall time and exit code;
- the machine before it, and during it: the system CPU per (test, phase), read from each test's ``status.json``, the
  GPU utilisation and memory, and the peak commit charge;
- the timing block and the sweep results of each test's ``lr_range.json``.

A failed command whose log carries a memory signature is infrastructure (the lead's brief): each (slice, seed) it did
not finish is run once more, alone. Any other failure stops the driver (exit 2), as does a failed retry (exit 3).

    $PY runs/experiments/lr_range_v2/driver.py --step A_first_cold --data-end 2021-05-19T23:00:00 --seeds 0

The driver imports neither neural_trade nor TensorFlow: the command runs in its own process, with
``PYTHONPATH=<this worktree>/src`` and one ``NT_PREFLIGHT_CACHE`` (``<this worktree>/runs/preflight_cache``) for all
steps, and without ``CUDA_VISIBLE_DEVICES``.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

import psutil

WT = Path(__file__).resolve().parents[3]
STUDY = WT / "runs" / "experiments" / "lr_range_v2"
LOGS = STUDY / "logs"                      # git-ignored (runs/experiments/*/logs/)
RECORD = STUDY / "driver_timing.jsonl"
CACHE = WT / "runs" / "preflight_cache"    # git-ignored; empty in a fresh worktree, so the first test's census is cold
CMD_BASE = ["-m", "neural_trade.cli", "lr-range", "configs/default.yaml", "--set", "CSV_PATH=Bitcoin_BTCUSDT.csv"]
TAG = "lr_range_v2"
LIMITS = {"gpu_fb_mb": 2000.0, "gpu_sm_median": 30.0, "commit_gb": 45.0, "c_free_gb": 10.0, "d_free_gb": 5.0,
          "cpu_pct": 15.0}
MEMORY_SIGNS = ("MemoryError", "ResourceExhausted", "OOM when allocating", "out of memory", "Unable to allocate",
                "paging file is too small", "WinError 1455", "CUDA_ERROR_OUT_OF_MEMORY", "bad_alloc")
GPU_WAIT_CAP_S = 2 * 3600                  # RUNBOOK: after about 2 hours of a busy GPU, stop and report


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class _PerfInfo(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t),
                ("PhysicalAvailable", ctypes.c_size_t), ("SystemCache", ctypes.c_size_t),
                ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t),
                ("HandleCount", wintypes.DWORD), ("ProcessCount", wintypes.DWORD), ("ThreadCount", wintypes.DWORD)]


def commit_gb() -> float | None:
    """The system commit charge in GB (what Win32_OperatingSystem's TotalVirtualMemorySize - FreeVirtualMemory
    gives)."""
    pi = _PerfInfo()
    pi.cb = ctypes.sizeof(pi)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb):
        return None
    return round(pi.CommitTotal * pi.PageSize / 2**30, 2)


def gpu_dmon(n: int = 10) -> tuple[list[float], list[float]]:
    """``nvidia-smi dmon -s um -c n``: per-second sm % and fb MB (columns: gpu sm mem enc dec jpg ofa fb bar1 ccpm)."""
    out = subprocess.run(["nvidia-smi", "dmon", "-s", "um", "-c", str(n)], capture_output=True, text=True,
                         timeout=120).stdout
    sm, fb = [], []
    for line in out.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        try:
            sm.append(0.0 if parts[1] == "-" else float(parts[1]))
            fb.append(float(parts[7]))
        except (IndexError, ValueError):
            continue
    return sm, fb


def gpu_query() -> tuple[float | None, float | None]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
        util, mem = (float(x) for x in out.split(","))
        return util, mem
    except Exception:
        return None, None


def machine_state() -> dict:
    sm, fb = gpu_dmon(10)
    return {"utc": now(), "gpu_sm_median": statistics.median(sm) if sm else None,
            "gpu_sm_max": max(sm) if sm else None, "gpu_fb_max_mb": max(fb) if fb else None,
            "commit_gb": commit_gb(), "c_free_gb": round(shutil.disk_usage("C:\\").free / 2**30, 1),
            "d_free_gb": round(shutil.disk_usage("D:\\").free / 2**30, 1),
            "cpu_pct_5s": psutil.cpu_percent(interval=5)}


def not_quiet(s: dict) -> list[str]:
    why = []
    if s["gpu_fb_max_mb"] is None or s["gpu_fb_max_mb"] > LIMITS["gpu_fb_mb"]:
        why.append(f"gpu fb {s['gpu_fb_max_mb']} MB")
    if s["gpu_sm_median"] is None or s["gpu_sm_median"] > LIMITS["gpu_sm_median"]:
        why.append(f"gpu sm median {s['gpu_sm_median']}%")
    if s["commit_gb"] is None or s["commit_gb"] >= LIMITS["commit_gb"]:
        why.append(f"commit {s['commit_gb']} GB")
    if s["c_free_gb"] < LIMITS["c_free_gb"]:
        why.append(f"C: {s['c_free_gb']} GB free")
    if s["d_free_gb"] < LIMITS["d_free_gb"]:
        why.append(f"D: {s['d_free_gb']} GB free")
    if s["cpu_pct_5s"] >= LIMITS["cpu_pct"]:
        why.append(f"cpu {s['cpu_pct_5s']}%")
    return why


def wait_quiet() -> tuple[dict, int]:
    """Wait until every check passes. A busy GPU is waited for at most GPU_WAIT_CAP_S, then the driver stops (exit
    4); the CPU, memory and disk checks are waited for without a time-out. Returns the passing state and how many
    checks failed before it."""
    t0, failed = time.monotonic(), 0
    while True:
        s = machine_state()
        why = not_quiet(s)
        if not why:
            return s, failed
        failed += 1
        print(f"[{s['utc']}] waiting: {', '.join(why)}", flush=True)
        if any(w.startswith("gpu") for w in why) and time.monotonic() - t0 > GPU_WAIT_CAP_S:
            print("the GPU stayed busy for 2 hours: stop (RUNBOOK 'GPU rules')", flush=True)
            raise SystemExit(4)
        time.sleep(30)


def slice_key(text) -> str:
    return re.sub(r"[^0-9]", "", str(text))[:12]


def test_record(run_dir: Path) -> dict:
    rec: dict = {"run_dir": run_dir.relative_to(WT).as_posix(), "run_id": run_dir.name}
    summary = run_dir / "lr_range.json"
    if summary.exists():
        s = json.loads(summary.read_text(encoding="utf-8"))
        rec.update(done=True, data_end=s["layout"].get("DATA_END"), seed=s.get("seed"), identity=s.get("identity"),
                   n_train=s["layout"].get("n_train"), batch=s["layout"].get("batch"), configured=s.get("configured"),
                   timing=s.get("timing"), preflight=s.get("preflight"),
                   groups={g: {k: v.get(k) for k in ("status", "steps", "k_min", "lr_at_min", "k_diverge", "lr_diverge",
                                                     "diverged_on", "descent", "lr_steepest", "band", "seconds",
                                                     "sec_per_step")}
                           for g, v in (s.get("groups") or {}).items()})
    else:
        try:
            st = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
        except Exception:
            st = {}
        rec.update(done=False, status=st)
    return rec


def run_command(step: str, data_ends: list[str], seeds: list[int], runs_dir_rel: str) -> dict:
    runs_dir = WT / runs_dir_rel
    runs_dir.mkdir(parents=True, exist_ok=True)
    before = {p.name for p in runs_dir.iterdir() if p.is_dir()}
    cmd = [sys.executable, *CMD_BASE, "--data-end", *data_ends, "--seeds", *[str(s) for s in seeds],
           "--runs-dir", runs_dir_rel, "--tag", TAG]
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(PYTHONPATH=str(WT / "src"), NT_PREFLIGHT_CACHE=str(CACHE), PYTHONIOENCODING="utf-8")
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"{step}.log"
    cache_entries = len(list(CACHE.glob("*.json"))) if CACHE.is_dir() else 0
    state0, n_waits = wait_quiet()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=WT, capture_output=True, text=True).stdout.strip()
    print(f"[{now()}] {step}: launch ({' '.join(cmd[1:])}); machine {state0}", flush=True)
    psutil.cpu_percent(interval=None)
    samples, gpu = [], []
    peak_commit = commit_gb() or 0.0
    phase_of: dict = {}
    utc0, t0 = now(), time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=WT, env=env, stdout=log, stderr=subprocess.STDOUT)
        last_gpu = -1e9
        while proc.poll() is None:
            time.sleep(2.0)
            t = time.perf_counter() - t0
            cpu = psutil.cpu_percent(interval=None)
            new = sorted(p for p in runs_dir.iterdir() if p.is_dir() and p.name not in before)
            run, phase = None, "startup"
            if new:
                run = new[-1].name                     # the newest: a run id starts with its UTC stamp
                try:
                    phase = json.loads((new[-1] / "status.json").read_text(encoding="utf-8")).get("phase") or "?"
                    phase_of[run] = phase
                except Exception:
                    phase = phase_of.get(run, "?")      # status.json is being rewritten: keep the last phase read
            samples.append({"t": round(t, 1), "cpu": cpu, "run": run, "phase": phase})
            if t - last_gpu >= 10.0:
                util, mem = gpu_query()
                c = commit_gb()
                peak_commit = max(peak_commit, c or 0.0)
                gpu.append({"t": round(t, 1), "util": util, "mem_mb": mem, "commit_gb": c})
                last_gpu = t
        rc = proc.returncode
    wall = time.perf_counter() - t0
    utc1 = now()
    new = sorted(p for p in runs_dir.iterdir() if p.is_dir() and p.name not in before)
    tests = [test_record(p) for p in new]
    # the system CPU per (test, phase) during the command (our own process included)
    by_phase: dict = {}
    for s in samples:
        by_phase.setdefault(f"{s['run'] or '-'} | {s['phase']}", []).append(s["cpu"])
    cpu_during = {k: {"n": len(v), "mean": round(statistics.fmean(v), 1), "max": max(v)} for k, v in by_phase.items()}
    sweep_cpu = [s["cpu"] for s in samples if str(s["phase"]).startswith("sweep")]
    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-300:]
    memory_sign = rc != 0 and any(sign in line for line in tail for sign in MEMORY_SIGNS)
    rec = {"step": step, "cmd": " ".join(["$PY", *cmd[1:]]), "cwd": WT.as_posix(), "pinned_head": head,
           "NT_PREFLIGHT_CACHE": CACHE.as_posix(), "cache_entries_before": cache_entries, "utc_start": utc0,
           "utc_end": utc1, "wall_s": round(wall, 2), "rc": rc, "memory_signature": memory_sign,
           "machine_before": state0, "quiet_checks_failed_before": n_waits, "logical_cpus": psutil.cpu_count(),
           "cpu_during_sweeps": ({"n": len(sweep_cpu), "mean": round(statistics.fmean(sweep_cpu), 1),
                                  "max": max(sweep_cpu)} if sweep_cpu else None),
           "cpu_during_by_phase": cpu_during,
           "gpu_during": {"n": len(gpu), "util_mean": round(statistics.fmean([g["util"] for g in gpu
                                                                              if g["util"] is not None]), 1)
                          if any(g["util"] is not None for g in gpu) else None,
                          "mem_max_mb": max((g["mem_mb"] for g in gpu if g["mem_mb"] is not None), default=None),
                          "samples": gpu},
           "commit_peak_gb": round(peak_commit, 2), "log": log_path.relative_to(WT).as_posix(), "tests": tests}
    with open(RECORD, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, sort_keys=False) + "\n")
    print(f"[{utc1}] {step}: rc {rc}, wall {wall:.1f} s, {sum(t.get('done', False) for t in tests)} of "
          f"{len(data_ends) * len(seeds)} tests done", flush=True)
    for t in tests:
        if t.get("done"):
            tm = t["timing"] or {}
            print(f"    {t['run_id']}: gpu_part_s {tm.get('gpu_part_s'):.1f}, sec_per_step {tm.get('sec_per_step'):.4f}, "
                  f"total_s {tm.get('total_s'):.1f}, preflight_s {tm.get('preflight_s'):.1f}; "
                  + "; ".join(f"{g} {v['status']} lr_at_min {v['lr_at_min']} lr_diverge {v['lr_diverge']}"
                              for g, v in t["groups"].items()), flush=True)
        else:
            print(f"    {t['run_id']}: NOT done ({t.get('status', {}).get('error')})", flush=True)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--step", required=True)
    ap.add_argument("--data-end", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--runs-dir", default="runs/experiments/lr_range_v2/runs")
    args = ap.parse_args(argv)
    rec = run_command(args.step, args.data_end, args.seeds, args.runs_dir)
    if rec["rc"] == 0:
        return 0
    done = {(slice_key(t["data_end"]), int(t["seed"])) for t in rec["tests"] if t.get("done")}
    missing = [(de, s) for de in args.data_end for s in args.seeds if (slice_key(de), s) not in done]
    if not rec["memory_signature"]:
        print(f"{args.step} failed without a memory signature (rc {rec['rc']}): stop; see {rec['log']}", flush=True)
        return 2
    print(f"{args.step} failed with a memory signature: run once more, alone: {missing}", flush=True)
    for de, s in missing:
        r = run_command(f"{args.step}_retry_{slice_key(de)}_s{s}", [de], [s], args.runs_dir)
        if r["rc"] != 0:
            print(f"the retry of ({de}, seed {s}) failed too (rc {r['rc']}): stop", flush=True)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
