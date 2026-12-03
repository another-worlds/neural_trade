"""NT-312 (1): train one engine cell 3x in DETERMINISTIC_GRU mode and 3x in the default mode, interleaved D, N, D, N, D, N.

Each run gets its own fresh --store under OUT. Before each launch: the GPU must be free (RUNBOOK "GPU rules": fb under
2000 MB and median sm under 30% over 10 samples), and the driver waits up to CPU_WAIT_S for system CPU below 15%,
then launches anyway and records the load (the machine is loaded tonight; timings are indicative, not D-018 evidence).
Writes OUT/driver_log.jsonl (one line per run). Launch from the pinned worktree with PYTHONPATH=<worktree>/src.
"""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil

WT = Path("D:/Разобрать/nt/nt_exp_312")
OUT = Path("D:/Разобрать/nt/neural_trade/runs/experiments/nt312_determinism")
PY = "C:/Users/Step/miniforge3/envs/nt/python"
SPECS = {"D": WT / "runs/experiments/nt312_determinism/specs/nt312_det.yaml",
         "N": WT / "runs/experiments/nt312_determinism/specs/nt312_default.yaml"}
ORDER = sys.argv[1] if len(sys.argv) > 1 else "DNDNDN"
CPU_WAIT_S = 180  # D1 waited 600 s and CPU never fell below 62%; shortened for the rest
GPU_CAP_S = 60 * 60


def gpu_sample():
    out = subprocess.run(["nvidia-smi", "dmon", "-s", "um", "-c", "10"], capture_output=True, text=True).stdout
    sm, fb = [], []
    for line in out.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        try:
            sm.append(float(parts[1]))
            fb.append(float(parts[7]))
        except (ValueError, IndexError):
            pass
    return (statistics.median(sm) if sm else None), (max(fb) if fb else None)


def log(rec):
    with open(OUT / "driver_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    used = 0.0
    counts = {"D": 0, "N": 0}
    if (OUT / "driver_log.jsonl").exists():
        for line in open(OUT / "driver_log.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r.get("event") == "run_end":
                used += r["wall_s"]
                counts[r["mode"]] += 1
    for mode in ORDER:
        counts[mode] += 1
        k = counts[mode]
        store = OUT / f"store_{mode}{k}"
        if store.exists():
            log({"event": "skip_exists", "store": str(store)})
            continue
        while True:
            sm, fb = gpu_sample()
            if sm is not None and sm <= 30 and fb is not None and fb <= 2000:
                break
            log({"event": "gpu_busy", "sm_median": sm, "fb_max": fb, "t": time.time()})
            time.sleep(60)
        t0 = time.time()
        cpu = psutil.cpu_percent(interval=5)
        while cpu >= 15 and time.time() - t0 < CPU_WAIT_S:
            cpu = psutil.cpu_percent(interval=10)
        cpu_wait = time.time() - t0
        if used > GPU_CAP_S:
            log({"event": "cap_reached", "used_s": used})
            break
        env = dict(os.environ)
        env["PYTHONPATH"] = str(WT / "src")
        env["PYTHONIOENCODING"] = "utf-8"
        env.pop("CUDA_VISIBLE_DEVICES", None)
        cmd = [PY, "-m", "neural_trade.cli", "scenario", "run", str(SPECS[mode]), "--store", str(store)]
        log({"event": "run_start", "mode": mode, "k": k, "store": str(store), "cpu_pct_before": cpu,
             "cpu_wait_s": round(cpu_wait, 1), "gpu_sm_median": sm, "gpu_fb_max": fb, "t": time.time(), "cmd": cmd})
        store.mkdir(parents=True)
        cpu_samples = []
        t1 = time.time()
        with open(store / "run.log", "w", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, cwd=str(WT), env=env, stdout=lf, stderr=subprocess.STDOUT)
            while p.poll() is None:
                cpu_samples.append(psutil.cpu_percent(interval=15))
        wall = time.time() - t1
        used += wall
        log({"event": "run_end", "mode": mode, "k": k, "store": str(store), "rc": p.returncode, "wall_s": round(wall, 1),
             "cpu_pct_during_median": statistics.median(cpu_samples) if cpu_samples else None,
             "cpu_pct_during_max": max(cpu_samples) if cpu_samples else None, "gpu_used_s_total": round(used, 1)})
    log({"event": "driver_done", "used_s": round(used, 1)})


if __name__ == "__main__":
    main()
