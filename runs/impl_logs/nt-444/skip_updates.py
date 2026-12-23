"""NT-444: the clip rule's default skip, in updates, from NT-434's per-step records.

The rule, written before the count (2026-12-23, the implementer of NT-444): the default number of opening updates
the clip rule does not judge is the smallest N such that, at EVERY update after the first N, at most half of the
trials had a group whose pre-clip norm was above the clip (``max(main, indicator) > clip_norm``: what the model's
counters ``grad_clip_steps_*`` count). Half is ``example_6h``'s ``max_clipped_share`` (0.5). The trials are the
calibrated CPU trials of ``example_6h`` on today's default network (``runs/experiments/nt434_clip_share/data/
cpu_cal_true*.jsonl``, no overrides): the setting ``example_6h`` runs since NT-444. The uncalibrated and GPU files
are printed for context and do not enter the rule.

Usage: python skip_updates.py [data_dir]   (default: runs/experiments/nt434_clip_share/data beside this repo)
Output: the table per update and the N, on stdout (committed as skip_updates.txt).
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "experiments" / "nt434_clip_share" / "data"
MAX_SHARE = 0.5
#: example_6h's own overrides (the screen layout); any other override is an injected setting
LAYOUT_KEYS = {"N_FOLDS", "VAL_FRACTION", "CAL_FRACTION", "MAX_SEQUENCE_COUNT", "DATA_END_PROTECTED_DAYS",
               "TRAIN_METRICS_EVERY", "FOLD_INDEX", "CSV_PATH"}


def load(pattern: str):
    """{update index (1-based): [(either group above, main above, indicator above, max group norm, batch size)]}"""
    out = defaultdict(list)
    files = sorted(DATA.glob(pattern))
    trials = 0
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if set(r.get("overrides") or {}) - LAYOUT_KEYS:
                continue   # an injected setting (e.g. LAMBDA_VAR): not today's default network
            clip = float(r["clip_norm"])
            trials += 1
            for k, s in enumerate(r["steps"], start=1):
                m, i = float(s["main"]), float(s["indicator"])
                out[k].append((max(m, i) > clip, m > clip, i > clip, max(m, i), int(r["batch_size"])))
    return out, files, trials


def table(by, title):
    print(f"\n{title}")
    print("update | trials | either group > clip | main > clip | indicator > clip | median of the larger group's norm")
    shares = {}
    for k in sorted(by):
        v = by[k]
        n = len(v)
        either = sum(e for e, *_ in v)
        shares[k] = either / n
        print(f"{k:6d} | {n:6d} | {either:3d} ({either / n:.2f})       | {sum(a for _, a, *_ in v):3d}         |"
              f" {sum(b for _, _, b, *_ in v):3d}              | {statistics.median(c for *_, c, _ in v):.1f}")
    return shares


cal, cal_files, n_cal = load("cpu_cal_true*.jsonl")
print(f"calibrated CPU trials of example_6h (default network): {n_cal} trials from {[p.name for p in cal_files]}")
shares = table(cal, "calibrated (the rule's data)")
above = [k for k, s in shares.items() if s > MAX_SHARE]
n_skip = max(above) if above else 0
print(f"\nupdates with more than {MAX_SHARE:.0%} of the trials above the clip: {above}")
print(f"N = {n_skip}: from update {n_skip + 1} on, at most {max((s for k, s in shares.items() if k > n_skip), default=0):.2f}"
      " of the trials had a group above the clip")
for name, pattern in (("uncalibrated CPU (context only)", "cpu_cal_false*.jsonl"),
                      ("uncalibrated GPU (context only)", "gpu_cal_false*.jsonl")):
    by, files, n = load(pattern)
    table(by, f"{name}: {n} trials from {[p.name for p in files]}")
