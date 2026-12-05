"""NT-337 criterion 2: N fresh-process runs of the harness tiny cell, and how many val_loss values they give.

usage: fresh_runs.py OUTDIR N [--parallel P] [--dgru 0|1] [--script diag_val.py] [--start K]
Each run is `diag_val.py OUTDIR/run_KK.json` in its own fresh interpreter (NT-335 round 2's cell: the same bars,
the stock tiny profile, control, fold -2, seed 0, probe off, DETERMINISTIC_GRU on unless --dgru 0), P at a time.
The summary lists the logged val_loss values with their counts, and every other logged key (loss and each
val_contrib_*) that is not the same in all runs.
"""
import argparse
import collections
import concurrent.futures
import json
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("n", type=int)
ap.add_argument("--parallel", type=int, default=2)
ap.add_argument("--dgru", type=int, default=1)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--script", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag_val.py"))
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)


def one(i):
    out = os.path.join(a.outdir, f"run_{i:02d}.json")
    t = time.time()
    p = subprocess.run([sys.executable, a.script, out, "--dgru", str(a.dgru)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        return i, None, round(time.time() - t), p.stderr[-2000:]
    return i, json.load(open(out)), round(time.time() - t), ""


results = {}
with concurrent.futures.ThreadPoolExecutor(a.parallel) as ex:
    for i, d, wall, err in ex.map(one, range(a.start, a.start + a.n)):
        results[i] = d
        lg = d["logged"][-1] if d else None
        print(f"run {i:02d}: {'FAILED ' + err[-300:] if d is None else repr(lg['val_loss'])} ({wall} s)", flush=True)
ok = {i: d for i, d in results.items() if d}
vals = collections.Counter(d["logged"][-1]["val_loss"] for d in ok.values())
print(f"\n{len(ok)} of {a.n} runs finished; logged val_loss values: {dict(vals)}")
keys = ["loss"] + [f"val_contrib.{k}" for k in next(iter(ok.values()))["logged"][-1]["val_contrib"]] if ok else []


def get(d, k):
    lg = d["logged"][-1]
    return lg["val_contrib"][k.split(".", 1)[1]] if k.startswith("val_contrib.") else lg[k]


varying = {k: dict(collections.Counter(get(d, k) for d in ok.values())) for k in keys}
varying = {k: v for k, v in varying.items() if len(v) > 1}
print("other logged keys that differ between runs:", varying or "none")
