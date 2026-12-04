"""NT-338 criterion 1: the cold knob census at the reference config (configs/default.yaml), base against new,
interleaved (base, new, base, new, ...), each in a fresh process with a fresh cache, the knob census alone
(run_census(maths=False): NT-325's 30 s) and then the whole preflight census (with the maths, NT-326's 60 s). The CPU
load is sampled for 2 s before each run, and the other python processes are listed.
Usage: python interleaved_cost.py <rounds>
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

PY = sys.executable
TREES = {"base": Path("D:/Разобрать/nt/nt_338_base"), "new": Path("D:/Разобрать/nt/nt_338")}
S = Path(__file__).resolve().parent
ONE = r"""
import json, os, sys, time
import neural_trade
from neural_trade.core.config import Config
from neural_trade.training import preflight as pf
cfg = Config.from_yaml(sys.argv[1])
maths = sys.argv[2] == "1"
t0 = time.perf_counter()
res = pf.run_census(cfg, maths=maths)
print(json.dumps({"wall": round(time.perf_counter() - t0, 2), "status": res["status"], "slowest_shard": res.get("seconds"),
                  "violations": sum(1 for f in res["findings"] if f.get("level", "violation") == "violation")}))
"""


def others():
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if (p.info["name"] or "").lower().startswith("python") and p.pid != os.getpid():
                cmd = " ".join(p.info["cmdline"] or [])
                if "envs\\nt" in cmd or "envs/nt" in cmd:
                    out.append(cmd[:110])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out


rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
for maths in (sys.argv[2].split(",") if len(sys.argv) > 2 else ("0", "1")):
    for r in range(rounds):
        for tag in ("base", "new"):
            tree = TREES[tag]
            cache = S / f"ilv_cache_{tag}"
            if cache.exists():
                shutil.rmtree(cache)
            env = dict(os.environ, PYTHONPATH=str(tree / "src"), NT_PREFLIGHT_CACHE=str(cache), CUDA_VISIBLE_DEVICES="-1",
                       TF_CPP_MIN_LOG_LEVEL="2", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
            env.pop("NT_PREFLIGHT_CENSUS", None)
            load = psutil.cpu_percent(interval=2.0)
            busy = [c for c in others() if "interleaved_cost" not in c and "neural_trade.training.preflight" not in c]
            proc = subprocess.run([PY, "-c", ONE, str(tree / "configs" / "default.yaml"), maths], env=env, cwd=str(tree),
                                  capture_output=True, text=True)
            line = (proc.stdout.strip().splitlines() or ["{}"])[-1]
            try:
                res = json.loads(line)
            except ValueError:
                res = {"error": proc.stderr[-400:]}
            print(f"{time.strftime('%H:%M:%S')} maths={maths} round {r + 1} {tag:4s} cpu-before {load:4.0f}% "
                  f"{json.dumps(res)} other nt processes: {len(busy)} {busy}", flush=True)
