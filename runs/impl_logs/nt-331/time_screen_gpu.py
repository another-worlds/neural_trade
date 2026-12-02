"""NT-331 criterion 3 on the GPU: interleaved screen timing, a9eaf39a (before) against cf390007 (NT-331 merged).

usage: python time_screen_gpu.py <repeats> <scratch_dir>
Same measurement as runs/impl_logs/nt-331/time_screen.py (configs/screens/example_6h.yaml cut to 1 slice x 1 seed,
4 trials, a fresh process per run), but on the GPU, with a quiet gate (RUNBOOK "GPU rules", NT-336): before each run,
wait until the system CPU is below 15% over 5 s, and record the load seen during the run.
"""
import json
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import psutil

PY = "C:/Users/Step/miniforge3/envs/nt/python"
ROOTS = {"before": "D:/Разобрать/nt/nt_t331_before", "after": "D:/Разобрать/nt/nt_t331_after"}
reps, scratch = int(sys.argv[1]), Path(sys.argv[2])
CODE = ("import sys, yaml;from pathlib import Path;from neural_trade.experiments.screen import ScreenSpec, run_screen;"
        "p=Path(sys.argv[1]);d=yaml.safe_load(p.read_text(encoding='utf-8'));d['slices']=d['slices'][:1];d['seeds']=[0];"
        "spec=ScreenSpec.from_dict(d, source=p, base_dir=p.parent);run_screen(spec, store=sys.argv[2])")


def quiet_gate():
    while True:
        load = psutil.cpu_percent(interval=5)
        if load < 15:
            return load
        print(f"  waiting: system CPU {load:.0f}%", flush=True)


res = {"before": [], "after": []}
for i in range(reps):
    for arm in ("before", "after"):
        root = ROOTS[arm]
        store = scratch / f"{arm}_{i}"
        gate = quiet_gate()
        env = dict(os.environ, PYTHONPATH=root + "/src", PYTHONIOENCODING="utf-8")
        env.pop("CUDA_VISIBLE_DEVICES", None)
        psutil.cpu_percent(interval=None)
        t0 = time.perf_counter()
        subprocess.run([PY, "-c", CODE, root + "/configs/screens/example_6h.yaml", str(store)], env=env, cwd=root,
                       check=True, capture_output=True)
        wall = time.perf_counter() - t0
        during = psutil.cpu_percent(interval=None)
        rows = [json.loads(line) for line in
                (store / "screens/example_6h/results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        rows.sort(key=lambda r: r["trial_index"])
        r = {"process_wall": wall, "trials": len(rows), "sum_trial_wall": sum(x["wall_s"] for x in rows),
             "sum_prep": sum(x["timings"]["prep_s"] for x in rows), "sum_train": sum(x["timings"]["train_s"] for x in rows),
             "median_trial_wall": st.median(x["wall_s"] for x in rows), "context": sorted({r["variance_context"] for r in rows}),
             "cpu_before": gate, "cpu_during": during}
        res[arm].append(r)
        print(arm, i, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)

print("\nsummary (mean +- sd over repeats; ratio = after / before; paired ratios of sum_train per repeat)")
for k in ("process_wall", "sum_trial_wall", "median_trial_wall", "sum_prep", "sum_train"):
    b = [x[k] for x in res["before"]]
    a = [x[k] for x in res["after"]]
    print(f"{k:18s} before {st.mean(b):8.3f} +- {st.stdev(b) if len(b) > 1 else 0:6.3f}   "
          f"after {st.mean(a):8.3f} +- {st.stdev(a) if len(a) > 1 else 0:6.3f}   ratio {st.mean(a) / st.mean(b):.4f}")
pr = [a["sum_train"] / b["sum_train"] for a, b in zip(res["after"], res["before"])]
print("paired sum_train ratios:", [round(x, 4) for x in pr], "mean", round(st.mean(pr), 4))
