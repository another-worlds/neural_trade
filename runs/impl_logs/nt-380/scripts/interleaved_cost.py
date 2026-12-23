"""NT-380 criterion 3: the cold knob census at the reference config (configs/default.yaml), base (a tree without the
change: the integration branch the head was merged with) against head, interleaved (base, head, base, head, ...), each
in a fresh process with a fresh cache:
the knob census alone (run_census(maths=False), NT-325's 30 s), at NT_PREFLIGHT_WORKERS (5 as NT-338 measured, unless
the caller's environment says otherwise). The CPU load is sampled for 2 s before each run, and the machine's commit
charge and the other python processes of the nt env are listed. Adapted from runs/impl_logs/nt-338/scripts/.

Usage: python interleaved_cost.py <rounds> <head checkout> <base tree>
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
rounds = int(sys.argv[1])
TREES = {"base": Path(sys.argv[3]), "head": Path(sys.argv[2])}
SCRATCH = Path("D:/Разобрать/nt/nt_scratch_1223/nt-380")
ONE = r"""
import json, os, sys, time
import neural_trade
from neural_trade.core.config import Config
from neural_trade.training import preflight as pf
cfg = Config.from_yaml(sys.argv[1])
t0 = time.perf_counter()
res = pf.run_census(cfg, maths=False)
rows = res.get("fields", {})
print(json.dumps({"wall": round(time.perf_counter() - t0, 2), "status": res["status"],
                  "slowest_shard": res.get("seconds"), "workers": res.get("workers"),
                  "knobs": len(rows), "statuses": sorted({r.get("status") for r in rows.values()}),
                  "clip": rows.get("GRAD_CLIP_NORM", {}).get("stage"),
                  "violations": sum(1 for f in res["findings"] if f.get("level", "violation") == "violation")}))
"""


def others():
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if (p.info["name"] or "").lower().startswith("python") and p.pid != os.getpid():
                cmd = " ".join(p.info["cmdline"] or [])
                if "envs\\nt" in cmd or "envs/nt" in cmd:
                    out.append(cmd[:100])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out


workers = os.environ.get("NT_PREFLIGHT_WORKERS", "5")
print(f"rounds {rounds}, NT_PREFLIGHT_WORKERS {workers}, head {TREES['head']}, base {TREES['base']}", flush=True)
for r in range(rounds):
    for tag in ("base", "head"):
        tree = TREES[tag]
        cache = SCRATCH / f"ilv_cache_{tag}"
        if cache.exists():
            shutil.rmtree(cache)
        env = dict(os.environ, PYTHONPATH=str(tree / "src"), NT_PREFLIGHT_CACHE=str(cache), CUDA_VISIBLE_DEVICES="-1",
                   TF_CPP_MIN_LOG_LEVEL="2", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                   NT_PREFLIGHT_WORKERS=workers)
        env.pop("NT_PREFLIGHT_CENSUS", None)
        load = psutil.cpu_percent(interval=2.0)
        vm = psutil.virtual_memory()
        busy = [c for c in others() if "interleaved_cost" not in c and "neural_trade.training.preflight" not in c]
        proc = subprocess.run([PY, "-c", ONE, str(tree / "configs" / "default.yaml")], env=env, cwd=str(tree),
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        line = (proc.stdout.strip().splitlines() or ["{}"])[-1]
        try:
            res = json.loads(line)
        except ValueError:
            res = {"error": proc.stderr[-400:]}
        print(f"{time.strftime('%H:%M:%S')} round {r + 1} {tag:4s} cpu-before {load:4.0f}% ram-used {vm.percent:.0f}% "
              f"{json.dumps(res)} other nt processes: {len(busy)}", flush=True)
