"""NT-331 criterion 3: interleaved timing of a small CPU screen, base (6a75dd80) against nt-331.

usage: python time_screen.py <repeats> <scratch_dir>
Each run is a fresh subprocess (cold caches) of configs/screens/example_6h.yaml on the bundled CSV, CPU only.
Reports per run: wall of the process, sum of the trials' wall_s, of prep_s (cache build + per-trial split) and of
train_s; and the first trial's prep_s (the cache build) against the median later trial's prep_s.
"""
import json, os, statistics as st, subprocess, sys, time
from pathlib import Path

PY = "C:/Users/Step/miniforge3/envs/nt/python"
ROOTS = {"before": "D:/Разобрать/nt/nt_331_base", "after": "D:/Разобрать/nt/nt_331"}
reps, scratch = int(sys.argv[1]), Path(sys.argv[2])
# the example spec cut to 1 slice x 1 seed (4 grid cells = 4 trials), so a repeat takes minutes on a loaded machine
CODE = ("import sys, yaml;from pathlib import Path;from neural_trade.experiments.screen import ScreenSpec, run_screen;"
        "p=Path(sys.argv[1]);d=yaml.safe_load(p.read_text(encoding='utf-8'));d['slices']=d['slices'][:1];d['seeds']=[0];"
        "spec=ScreenSpec.from_dict(d, source=p, base_dir=p.parent);run_screen(spec, store=sys.argv[2])")
res = {"before": [], "after": []}
for i in range(reps):
    for arm in ("before", "after"):
        root = ROOTS[arm]
        store = scratch / f"{arm}_{i}"
        env = dict(os.environ, PYTHONPATH=root + "/src", CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
        t0 = time.perf_counter()
        subprocess.run([PY, "-c", CODE, root + "/configs/screens/example_6h.yaml", str(store)], env=env, cwd=root,
                       check=True, capture_output=True)
        wall = time.perf_counter() - t0
        rows = [json.loads(l) for l in (store / "screens/example_6h/results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rows.sort(key=lambda r: r["trial_index"])
        ctx = {r["variance_context"] for r in rows}
        r = {"process_wall": wall, "trials": len(rows), "sum_trial_wall": sum(x["wall_s"] for x in rows),
             "sum_prep": sum(x["timings"]["prep_s"] for x in rows), "sum_train": sum(x["timings"]["train_s"] for x in rows),
             "first_prep": rows[0]["timings"]["prep_s"], "median_later_prep": st.median(x["timings"]["prep_s"] for x in rows[1:]),
             "median_trial_wall": st.median(x["wall_s"] for x in rows), "context": sorted(ctx)}
        res[arm].append(r)
        print(arm, i, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
print("\nsummary (mean +- sd over repeats; ratio = after / before)")
for k in ("process_wall", "sum_trial_wall", "median_trial_wall", "sum_prep", "sum_train", "first_prep", "median_later_prep"):
    b = [x[k] for x in res["before"]]; a = [x[k] for x in res["after"]]
    print(f"{k:20s} before {st.mean(b):8.3f} +- {st.stdev(b) if len(b) > 1 else 0:6.3f}   after {st.mean(a):8.3f} +- {st.stdev(a) if len(a) > 1 else 0:6.3f}   ratio {st.mean(a)/st.mean(b):.3f}")
