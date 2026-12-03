"""NT-326 repair round 2: the defect battery (defects_v4.py) on the default at N = 3 and 4 under the census draws k = 0
and 22, at most ``workers`` cells at a time (each a TF process of 2-3.5 GB on a machine near its commit limit). A cell
that dies (an allocation failure on the full machine) is started again, up to 4 times: defects_v4.py resumes at the
defect it had not finished, so a crash loses no result and is never counted as a result. Every restart is logged.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python run_defects.py <worktree> <thresholds file> [workers]
"""
import os
import subprocess
import sys
import time
from pathlib import Path

WT, THR = Path(sys.argv[1]), sys.argv[2]
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
OUT = WT / "runs/impl_logs/nt-326/round2/defects"
OUT.mkdir(parents=True, exist_ok=True)
cells = [(3, 0), (4, 0), (3, 22), (4, 22)]
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="2", PYTHONIOENCODING="utf-8",
           PYTHONPATH=str(WT / "src"))
pending = [(n, k, 1) for n, k in cells]
running = []
t0 = time.time()
while pending or running:
    while pending and len(running) < WORKERS:
        n, k, attempt = pending.pop(0)
        log = open(OUT / f"defects_N{n}_k{k}.log", "a", encoding="utf-8")
        log.write(f"--- attempt {attempt}, {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
        log.flush()
        proc = subprocess.Popen([sys.executable, str(WT / "runs/impl_logs/nt-326/round2/defects_v4.py"), str(WT),
                                 str(OUT / f"defects_N{n}_k{k}.json"), str(n), str(k), THR],
                                env=env, stdout=log, stderr=subprocess.STDOUT)
        running.append((n, k, attempt, proc, log))
    time.sleep(5)
    for item in list(running):
        n, k, attempt, proc, log = item
        if proc.poll() is None:
            continue
        running.remove(item)
        log.close()
        text = (OUT / f"defects_N{n}_k{k}.log").read_text(encoding="utf-8", errors="replace")
        finished = "-- default N=" in text.split(f"--- attempt {attempt},")[-1]
        state = "finished" if finished else ("RESTART" if attempt < 4 else "GAVE UP")
        print(f"N={n} k={k} attempt {attempt}: rc {proc.returncode}, {state} ({time.time() - t0:.0f} s)", flush=True)
        if not finished and attempt < 4:
            pending.append((n, k, attempt + 1))
            time.sleep(30)
