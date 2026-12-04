"""NT-338 scratch: the cold census cost at a config, per subprocess (knob shards and maths parts), as run_census runs
them side by side. Usage: python cost_probe.py <tag> <config.yaml> [workers]

Prints the wall time of each subprocess, the per-shard census seconds, the knob count per shard and the merged result
of run_census itself (a second, independent cold call), and writes the merged census JSON next to this script.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.training import preflight as pf

tag, cfg_path = sys.argv[1], sys.argv[2]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else pf._workers()
out_dir = Path(__file__).resolve().parent / f"cost_{tag}"
if out_dir.exists():
    shutil.rmtree(out_dir)
out_dir.mkdir(parents=True)
cfg = Config.from_yaml(cfg_path)


def load():
    try:
        import psutil
        return f"cpu {psutil.cpu_percent(interval=1.0):.0f}%"
    except ImportError:
        return "cpu n/a"


print("before:", load(), flush=True)
# 1. the subprocesses one by one in parallel, timed separately (the same commands run_census uses)
with tempfile.TemporaryDirectory(prefix="nt338_probe_") as tmp:
    cj = Path(tmp) / "config.json"
    cj.write_text(json.dumps(cfg.to_dict(), default=str), encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="2", PYTHONIOENCODING="utf-8")
    src_root = str(Path(pf.__file__).resolve().parents[2])
    env["PYTHONPATH"] = src_root + os.pathsep + env.get("PYTHONPATH", "")
    procs = []
    t0 = time.perf_counter()
    for i in range(workers):
        out = Path(tmp) / f"census_{i}.json"
        cmd = [sys.executable, "-m", "neural_trade.training.preflight", "--census-json", str(cj), str(out),
               "--shard", str(i), str(workers)]
        procs.append((f"shard{i}", out, subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                                         text=True), time.perf_counter()))
    from neural_trade.training import preflight_maths as pm
    thr = pm.load_thresholds()
    steps = int((thr or {}).get("overfit", {}).get("steps", pm.DEFAULT_STEPS))
    for name, part, extra in (("maths_a", ["terms", "units", "gradient"], []),
                              ("maths_b", ["overfit"], ["--steps", str(steps)])):
        out = Path(tmp) / f"{name}.json"
        cmd = [sys.executable, "-m", "neural_trade.training.preflight", "--maths-json", str(cj), str(out),
               "--parts", *part] + extra
        procs.append((name, out, subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                                  text=True), time.perf_counter()))
    done = {}
    pending = list(procs)
    while pending:
        for item in list(pending):
            label, out, proc, ts = item
            if proc.poll() is not None:
                done[label] = (time.perf_counter() - ts, proc.returncode, out.read_text(encoding="utf-8")
                               if out.exists() else None, proc.stderr.read()[-800:])
                pending.remove(item)
        time.sleep(0.05)
    wall = time.perf_counter() - t0
    print(f"all subprocesses: {wall:.2f} s wall, workers {workers}")
    for label, (sec, rc, text, err) in sorted(done.items()):
        if rc != 0 or text is None:
            print(f"  {label}: FAILED rc {rc}: {err}")
            continue
        res = json.loads(text)
        if label.startswith("shard"):
            print(f"  {label}: wall {sec:6.2f} s, census seconds {res['seconds']:6.2f}, knobs {res['knobs']:2d}: "
                  f"{sorted(res['fields'])}")
            (out_dir / f"{label}.json").write_text(text, encoding="utf-8")
        else:
            print(f"  {label}: wall {sec:6.2f} s, seconds {res.get('seconds')}, timings {res.get('timings')}")
print("after:", load(), flush=True)

# 2. run_census itself, cold, with its own cache directory: the knob census alone (NT-325's 30 s), then both parts
os.environ.pop(pf.CENSUS_ENV, None)
os.environ[pf.CACHE_ENV] = str(out_dir / "cache_knobs")
print("load before the knob census:", load(), flush=True)
t0 = time.perf_counter()
knobs_only = pf.run_census(cfg, workers=workers, maths=False)
print(f"run_census knob census only, cold: {time.perf_counter() - t0:.2f} s (status {knobs_only['status']}, slowest "
      f"shard {knobs_only.get('seconds')}); load after: {load()}", flush=True)
os.environ[pf.CACHE_ENV] = str(out_dir / "cache")
print("load before the full census:", load(), flush=True)
t0 = time.perf_counter()
res = pf.run_census(cfg, workers=workers)
t1 = time.perf_counter()
hot = pf.run_census(cfg, workers=workers)
t2 = time.perf_counter()
print(f"run_census cold {t1 - t0:.2f} s (status {res['status']}, slowest shard {res.get('seconds')}), "
      f"cached {t2 - t1:.4f} s ({hot.get('cached')})")
print("load after run_census:", load())
(out_dir / "census.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
from collections import Counter
print("statuses:", Counter(r["status"] for r in res["fields"].values()))
viol = [f for f in res["findings"] if f.get("level", "violation") == "violation"]
print("violations:", [(f["kind"], f["field"]) for f in viol])
for name, row in sorted(res["fields"].items()):
    print(f"  {name:26s} {row['status']:18s} {row.get('stage', ''):16s} {row.get('seconds', '')!s:7s} "
          f"{(row.get('effect') or {}).get('observable', '')[:28]:28s} {str(row.get('reason', ''))[:60]}")
