"""NT-424 criterion 3 (with NT-419 criterion 2): today's reference cell memory, one lone cell and one N = 2 pair.

Run from the pinned worktree with PYTHONPATH=<worktree>/src. Each phase waits for the machine gate (machine.py, a copy of
nt417_overfit_s2/nt417_machine.py: GPU free, commit < 55 GB, C: >= 10 GB, no pytest -n), records the card's memory before,
starts the cell(s) of today's default reference setup (configs/default.yaml, BATCH_SIZE 256) for EPOCHS epochs with
`neural-trade train`, and samples nvidia-smi every 500 ms (memory.used, pstate, util, PCIe link) into smi_<phase>.csv.
Per-cell need = (peak memory.used - memory.used before) / N, the method of NT-356's cells_wall.tsv.

    python driver.py lone|pair
"""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[3]
sys.path.insert(0, str(HERE))
import machine  # noqa: E402

PY = "C:/Users/Step/miniforge3/envs/nt/python"
EPOCHS = 4
STORE = HERE / "cells"
KILL_C_GB = 8.0   # added after the lone cell peaked at 51.8 GB of commit (stricter than the 5 GB stop)


def log(msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)
    with open(HERE / "driver_log.txt", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def smi_used():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,pstate", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30).stdout.strip().split(",")
    return float(out[0]), out[1].strip()


def main(phase):
    n = {"lone": 1, "pair": 2}[phase]
    gate = machine.wait_gpu_gate(log)
    cpu = machine.cpu_load()
    time.sleep(5)
    before = [smi_used() for _ in range(5)]
    fb_before = min(b[0] for b in before)
    log(f"{phase}: gate {gate}; cpu {cpu:.1f}%; fb before {fb_before:.0f} MiB ({before[-1][1]})")
    smi_path = HERE / f"smi_{phase}.csv"
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,pstate,utilization.gpu,"
                            "pcie.link.gen.current,pcie.link.width.current", "--format=csv,noheader,nounits",
                            "-lms", "500"], stdout=open(smi_path, "w", encoding="utf-8"))
    env = dict(__import__("os").environ, PYTHONPATH=str(WT / "src"), PYTHONIOENCODING="utf-8")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    procs = []
    t0 = time.time()
    for i in range(n):
        name = f"nt424m_{phase}{'' if n == 1 else i + 1}"
        lf = open(HERE / "logs" / f"{name}.log", "w", encoding="utf-8")
        cmd = [PY, "-c", "import sys; from neural_trade.cli import main; sys.exit(main())", "train",
               "--config", str(WT / "configs/default.yaml"), "--epochs", str(EPOCHS), "--runs-dir", str(STORE),
               "--name", name, "--tag", "nt424m", "--no-baselines"]
        procs.append((name, subprocess.Popen(cmd, cwd=str(WT), env=env, stdout=lf, stderr=subprocess.STDOUT)))
    peak_commit = 0.0
    cfh = open(HERE / f"commit_{phase}.tsv", "w", encoding="utf-8")
    cfh.write("elapsed_s\tcommit_gb\tc_free_gb\n")
    while any(p.poll() is None for _, p in procs):
        cg, cf = machine.commit_gb(), machine.c_free_gb()
        cfh.write(f"{time.time() - t0:.1f}\t{cg:.2f}\t{cf:.2f}\n")
        cfh.flush()
        peak_commit = max(peak_commit, cg)
        if cf < KILL_C_GB:
            log(f"C: below {KILL_C_GB} GB: killing")
            for _, p in procs:
                machine.kill_tree(p.pid)
            break
        if time.time() - t0 > 20 * 60:
            log("timeout 20 min: killing")
            for _, p in procs:
                machine.kill_tree(p.pid)
            break
        time.sleep(2)
    wall = time.time() - t0
    time.sleep(3)
    smi.terminate()
    rows = []
    for ln in smi_path.read_text(encoding="utf-8").splitlines():
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) == 6:
            try:
                rows.append({"used": float(parts[1]), "pstate": parts[2], "util": float(parts[3]),
                             "gen": parts[4], "width": parts[5]})
            except ValueError:
                pass
    peak = max(r["used"] for r in rows)
    links = sorted({(r["gen"], r["width"]) for r in rows if r["util"] >= 30})
    out = {"phase": phase, "n": n, "epochs": EPOCHS, "start_utc": datetime.fromtimestamp(t0, timezone.utc).isoformat(),
           "wall_s": round(wall, 1), "cpu_load_pct_before": cpu, "gate": gate, "fb_before_mib": fb_before,
           "fb_peak_mib": peak, "per_cell_mib": round((peak - fb_before) / n, 1), "peak_commit_gb": round(peak_commit, 1),
           "links_under_load": links, "pstates": sorted({r["pstate"] for r in rows}),
           "exit_codes": {nm: p.returncode for nm, p in procs}, "cells": [nm for nm, _ in procs]}
    (HERE / f"result_{phase}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"{phase}: {json.dumps(out)}")


if __name__ == "__main__":
    (HERE / "logs").mkdir(exist_ok=True)
    main(sys.argv[1])
