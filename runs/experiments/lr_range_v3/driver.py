"""lr_range_v3's measurement driver (NT-404 point 2; runs/experiments/lr_range_v3/SPEC.md section 7).

It runs the SPEC's commands ("Order of runs", "Commands") one step at a time and adds nothing to them. Every step is
`$PY -m neural_trade.cli lr-range configs/default.yaml --set CSV_PATH=Bitcoin_BTCUSDT.csv --other-group frozen
--curve eval --set DETERMINISTIC_GRU=<det> [--pair-seeds] --data-end ... --seeds ... --runs-dir ... --tag ...`.

Before each step it waits for the machine checks of RUNBOOK "GPU rules", RUNBOOK "Traps on this machine" and the
lead's brief of 2026-12-05:

- the GPU free: over 10 one-second samples of ``nvidia-smi dmon -s um``, fb at most 2000 MB and the median sm at most
  30%;
- the commit charge below 45 GB; C: at least 10 GB free; D: at least 5 GB free;
- no ``pytest ... -n`` process on the machine (a failed process query counts as busy);
- the system CPU below 15% over 5 s, waited for without a time-out (a timing needs a quiet CPU, NT-336).

During the step it records the system CPU per (test, phase), read from each test's ``status.json``, the GPU
utilisation and memory and the commit charge. If C: falls below 5 GB free it stops the command (the process tree)
and exits 5: the lead's brief says stop and report.

After the step it appends one JSON line to ``driver_timing.jsonl``: the command, its wall time and exit code, the
machine before and during it, and each test's timing block and sweep results. A failed command whose log carries a
memory signature is infrastructure: each (slice, seed) it did not finish is run once more, alone. Any other failure
stops the driver (exit 2), as does a failed retry (exit 3).

    $PY runs/experiments/lr_range_v3/driver.py --step A_test1 --det true --runs-dir runs/experiments/lr_range_v3/runs \
        --tag lr_range_v3 --data-end 2018-05-01T00:00:00 --seeds 0

The driver imports neither neural_trade nor TensorFlow: the command runs in its own process, with
``PYTHONPATH=<this worktree>/src``, one ``NT_PREFLIGHT_CACHE`` (``<this worktree>/runs/preflight_cache``, empty before
step A, so test 1's census is cold) for all steps, and without ``CUDA_VISIBLE_DEVICES``.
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
STUDY = WT / "runs" / "experiments" / "lr_range_v3"
LOGS = STUDY / "logs"                      # git-ignored (runs/experiments/*/logs/)
RECORD = STUDY / "driver_timing.jsonl"
CACHE = WT / "runs" / "preflight_cache"    # git-ignored; empty in this fresh worktree, so test 1's census is cold
CMD_BASE = ["-m", "neural_trade.cli", "lr-range", "configs/default.yaml", "--set", "CSV_PATH=Bitcoin_BTCUSDT.csv",
            "--other-group", "frozen", "--curve", "eval"]
LIMITS = {"gpu_fb_mb": 2000.0, "gpu_sm_median": 30.0, "commit_gb": 45.0, "c_free_gb": 10.0, "d_free_gb": 5.0,
          "cpu_pct": 15.0}
C_STOP_GB = 5.0                            # the lead's brief: C: below 5 GB free during a run: stop and report
PASSES, PASS_GAP_S = 1, 60.0               # consecutive passing checks before a launch, and their spacing (--passes)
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


def c_free_gb() -> float:
    return round(shutil.disk_usage("C:\\").free / 2**30, 2)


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


def pytest_n_running() -> list[str] | None:
    """The command lines of ``pytest ... -n`` processes on the machine; None when the query failed (busy)."""
    found = []
    try:
        for p in psutil.process_iter(["name", "cmdline"]):
            try:
                cmd = p.info.get("cmdline") or []
            except (psutil.Error, OSError):
                continue
            text = " ".join(str(c) for c in cmd)
            if "pytest" in text and re.search(r"(^|\s)-n(\s|=|\d)", text):
                found.append(f"{p.pid}: {text[:160]}")
    except Exception:
        return None
    return found


def nt_python_processes() -> list[str]:
    """The ``nt`` env's python processes other than this one, for the record (WDDM shows no per-process GPU use)."""
    found = []
    try:
        for p in psutil.process_iter(["exe", "cmdline"]):
            try:
                exe = (p.info.get("exe") or "").lower()
                cmd = " ".join(str(c) for c in (p.info.get("cmdline") or []))
            except (psutil.Error, OSError):
                continue
            if p.pid != os.getpid() and "envs\\nt\\python" in exe.replace("/", "\\"):
                found.append(f"{p.pid}: {cmd[:140]}")
    except Exception:
        return ["process query failed"]
    return found


def machine_state() -> dict:
    sm, fb = gpu_dmon(10)
    pyt = pytest_n_running()
    return {"utc": now(), "gpu_sm_median": statistics.median(sm) if sm else None,
            "gpu_sm_max": max(sm) if sm else None, "gpu_fb_max_mb": max(fb) if fb else None,
            "commit_gb": commit_gb(), "c_free_gb": c_free_gb(),
            "d_free_gb": round(shutil.disk_usage("D:\\").free / 2**30, 1),
            "pytest_n": pyt, "cpu_pct_5s": psutil.cpu_percent(interval=5), "nt_python": nt_python_processes()}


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
    if s["pytest_n"] is None:
        why.append("process query failed (counted as busy)")
    elif s["pytest_n"]:
        why.append(f"pytest -n running: {s['pytest_n']}")
    if s["cpu_pct_5s"] >= LIMITS["cpu_pct"]:
        why.append(f"cpu {s['cpu_pct_5s']}%")
    return why


def wait_quiet() -> tuple[dict, int]:
    """Wait until every check passes PASSES times in a row, PASS_GAP_S apart (the lead's brief of NT-404's test-9
    re-run: check twice, 60 s apart). A busy GPU is waited for at most GPU_WAIT_CAP_S, then the driver stops (exit
    4); the CPU, memory, disk and suite checks are waited for without a time-out. Returns the last passing state and
    how many checks failed before it."""
    t0, failed, passed = time.monotonic(), 0, 0
    while True:
        s = machine_state()
        why = not_quiet(s)
        if not why:
            passed += 1
            if passed >= PASSES:
                return s, failed
            print(f"[{s['utc']}] check {passed} of {PASSES} passed; the next in {PASS_GAP_S:.0f} s", flush=True)
            time.sleep(PASS_GAP_S)
            continue
        passed = 0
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
        keys = ("status", "steps", "k_min", "lr_at_min", "k_diverge", "lr_diverge", "diverged_on", "descent", "rebound",
                "lr_steepest", "band", "seconds", "sec_per_step", "sec_per_eval", "frozen_group_unchanged",
                "ind_logit_move_at_min", "ind_logit_move_at_configured", "k_configured_indicator")
        rec.update(done=True, data_end=s["layout"].get("DATA_END"), seed=s.get("seed"), identity=s.get("identity"),
                   n_train=s["layout"].get("n_train"), batch=s["layout"].get("batch"), configured=s.get("configured"),
                   sweep=s.get("sweep"), spec_sha256=s.get("spec_sha256"), timing=s.get("timing"),
                   preflight=s.get("preflight"),
                   groups={g: {k: v.get(k) for k in keys} for g, v in (s.get("groups") or {}).items()})
    else:
        try:
            st = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
        except Exception:
            st = {}
        rec.update(done=False, status=st)
    return rec


def kill_tree(proc: subprocess.Popen) -> None:
    try:
        parent = psutil.Process(proc.pid)
        for child in parent.children(recursive=True):
            child.kill()
        parent.kill()
    except psutil.Error:
        pass


def run_command(step: str, det: str, data_ends: list[str], seeds: list[int], runs_dir_rel: str, tag: str,
                pair_seeds: bool) -> dict:
    runs_dir = WT / runs_dir_rel
    runs_dir.mkdir(parents=True, exist_ok=True)
    before = {p.name for p in runs_dir.iterdir() if p.is_dir()}
    cmd = [sys.executable, *CMD_BASE, "--set", f"DETERMINISTIC_GRU={det}"]
    if pair_seeds:
        cmd.append("--pair-seeds")
    cmd += ["--data-end", *data_ends, "--seeds", *[str(s) for s in seeds], "--runs-dir", runs_dir_rel, "--tag", tag]
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(PYTHONPATH=str(WT / "src"), NT_PREFLIGHT_CACHE=str(CACHE), PYTHONIOENCODING="utf-8")
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"{step}.log"
    cache_entries = len(list(CACHE.rglob("*.json"))) if CACHE.is_dir() else 0
    state0, n_waits = wait_quiet()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=WT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs", "scripts"], cwd=WT,
                           capture_output=True, text=True).stdout.strip()
    print(f"[{now()}] {step}: launch ({' '.join(cmd[1:])}); machine {state0}", flush=True)
    psutil.cpu_percent(interval=None)
    samples, gpu = [], []
    peak_commit = commit_gb() or 0.0
    min_c_free = c_free_gb()
    phase_of: dict = {}
    stopped_for_c = False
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
                cf = c_free_gb()
                peak_commit = max(peak_commit, c or 0.0)
                min_c_free = min(min_c_free, cf)
                gpu.append({"t": round(t, 1), "util": util, "mem_mb": mem, "commit_gb": c, "c_free_gb": cf})
                last_gpu = t
                if cf < C_STOP_GB:
                    print(f"[{now()}] C: has {cf} GB free (< {C_STOP_GB}): stopping the command", flush=True)
                    kill_tree(proc)
                    stopped_for_c = True
                    break
        proc.wait()
        rc = proc.returncode
    wall = time.perf_counter() - t0
    utc1 = now()
    new = sorted(p for p in runs_dir.iterdir() if p.is_dir() and p.name not in before)
    tests = [test_record(p) for p in new]
    by_phase: dict = {}
    for s in samples:
        by_phase.setdefault(f"{s['run'] or '-'} | {s['phase']}", []).append(s["cpu"])
    cpu_during = {k: {"n": len(v), "mean": round(statistics.fmean(v), 1), "max": max(v)} for k, v in by_phase.items()}
    sweep_cpu = [s["cpu"] for s in samples if str(s["phase"]).startswith("sweep")]
    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-300:]
    memory_sign = rc != 0 and any(sign in line for line in tail for sign in MEMORY_SIGNS)
    rec = {"step": step, "cmd": " ".join(["$PY", *cmd[1:]]), "cwd": WT.as_posix(), "pinned_head": head,
           "tracked_code_dirty": bool(dirty), "NT_PREFLIGHT_CACHE": CACHE.as_posix(),
           "cache_entries_before": cache_entries, "utc_start": utc0, "utc_end": utc1, "wall_s": round(wall, 2),
           "rc": rc, "memory_signature": memory_sign, "stopped_for_c_drive": stopped_for_c,
           "gates": {**LIMITS, "passes": PASSES, "pass_gap_s": PASS_GAP_S},
           "machine_before": state0, "quiet_checks_failed_before": n_waits, "logical_cpus": psutil.cpu_count(),
           "cpu_during_sweeps": ({"n": len(sweep_cpu), "mean": round(statistics.fmean(sweep_cpu), 1),
                                  "max": max(sweep_cpu)} if sweep_cpu else None),
           "cpu_during_by_phase": cpu_during,
           "gpu_during": {"n": len(gpu), "util_mean": round(statistics.fmean([g["util"] for g in gpu
                                                                              if g["util"] is not None]), 1)
                          if any(g["util"] is not None for g in gpu) else None,
                          "mem_max_mb": max((g["mem_mb"] for g in gpu if g["mem_mb"] is not None), default=None),
                          "samples": gpu},
           "commit_peak_gb": round(peak_commit, 2), "c_free_min_gb": min_c_free,
           "log": log_path.relative_to(WT).as_posix(), "tests": tests}
    with open(RECORD, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, sort_keys=False) + "\n")
    print(f"[{utc1}] {step}: rc {rc}, wall {wall:.1f} s, {sum(t.get('done', False) for t in tests)} test(s) done; "
          f"commit peak {peak_commit:.1f} GB, C: min {min_c_free:.1f} GB free", flush=True)
    for t in tests:
        if t.get("done"):
            tm = t["timing"] or {}
            print(f"    {t['run_id']}: identity {t['identity']}, gpu_part_s {tm.get('gpu_part_s'):.1f}, "
                  f"sec_per_step {tm.get('sec_per_step'):.4f}, sec_per_eval {tm.get('sec_per_eval')}, "
                  f"trace_s {tm.get('trace_s')}, eval_trace_s {tm.get('eval_trace_s')}, total_s {tm.get('total_s'):.1f}, "
                  f"preflight_s {tm.get('preflight_s'):.1f}; "
                  + "; ".join(f"{g} {v['status']} k_min {v['k_min']} lr_at_min {v['lr_at_min']} k_div {v['k_diverge']} "
                              f"frozen_ok {v['frozen_group_unchanged']}" for g, v in t["groups"].items()), flush=True)
        else:
            print(f"    {t['run_id']}: NOT done ({t.get('status', {}).get('error')})", flush=True)
    return rec


def main(argv=None) -> int:
    global CACHE, PASSES, PASS_GAP_S
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--step", required=True)
    ap.add_argument("--det", required=True, choices=["true", "false"], help="DETERMINISTIC_GRU")
    ap.add_argument("--data-end", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pair-seeds", action="store_true")
    ap.add_argument("--cache", default=None,
                    help="the NT_PREFLIGHT_CACHE to use (default <worktree>/runs/preflight_cache); a fresh folder makes the "
                         "census cold")
    ap.add_argument("--cpu-limit", type=float, default=LIMITS["cpu_pct"],
                    help="wait until system CPU is below this (default 15%%, the timing gate); a run whose timing is not "
                         "used may lift it while another agent's CPU work runs (the load is still recorded)")
    ap.add_argument("--passes", type=int, default=PASSES, help="consecutive passing machine checks before the launch")
    ap.add_argument("--pass-gap", type=float, default=PASS_GAP_S, help="seconds between those checks")
    args = ap.parse_args(argv)
    if args.cache:
        CACHE = Path(args.cache)
    LIMITS["cpu_pct"] = float(args.cpu_limit)
    PASSES, PASS_GAP_S = max(1, int(args.passes)), float(args.pass_gap)
    rec = run_command(args.step, args.det, args.data_end, args.seeds, args.runs_dir, args.tag, args.pair_seeds)
    if rec["stopped_for_c_drive"]:
        print(f"{args.step} stopped: C: fell below {C_STOP_GB} GB free; stop and report (the lead's brief)", flush=True)
        return 5
    if rec["rc"] == 0:
        return 0
    pairs = (list(zip(args.data_end, args.seeds)) if args.pair_seeds
             else [(de, s) for de in args.data_end for s in args.seeds])
    done = {(slice_key(t["data_end"]), int(t["seed"])) for t in rec["tests"] if t.get("done")}
    missing = [(de, s) for de, s in pairs if (slice_key(de), s) not in done]
    if not rec["memory_signature"]:
        print(f"{args.step} failed without a memory signature (rc {rec['rc']}): stop; see {rec['log']}", flush=True)
        return 2
    print(f"{args.step} failed with a memory signature: run once more, alone: {missing}", flush=True)
    for de, s in missing:
        r = run_command(f"{args.step}_retry_{slice_key(de)}_s{s}", args.det, [de], [s], args.runs_dir, args.tag, False)
        if r["stopped_for_c_drive"]:
            return 5
        if r["rc"] != 0:
            print(f"the retry of ({de}, seed {s}) failed too (rc {r['rc']}): stop", flush=True)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
