"""NT-444 criterion 3: ``example_6h``'s 16 trials on the CPU under the new clip rule, then two injected defects that
must fail on the clip rule itself, in ONE process, one screen after another (the machine's night rules: one TensorFlow
process, ``NT_PREFLIGHT_WORKERS=1``, after ``gate.py --needs 6``).

The defects are trial 8's configuration (LR 1e-3, batch 64, slice 2025-10-20, seed 0) with one setting changed:

* ``LAMBDA_NLL_OUTER: 1000`` (the NLL term x1000; an outer multiplier, which the calibration leaves alone unless
  ``CALIB_OUTER``, so the x1000 survives it: ``LAMBDA_VAR`` x1000 would be clamped to ``CALIB_LAMBDA_MAX`` 20);
* ``LR: 0.1`` (the learning rate x100; the indicator LR follows it through ``INDICATOR_LR_MULT``).

Each runs as its own screen (the spec ``example_6h`` with ``name``, ``grid`` and the setting changed), through
``run_screen`` with the spec's own ``run`` (calibrated, 6 epochs, reused graph) and ``rules``.

Usage (from the worktree root; the store is scratch, the rows and the summary are copied here):
  PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 NT_PREFLIGHT_WORKERS=1 \
      $PY runs/impl_logs/nt-444/run_example_6h.py [--store D:/Разобрать/nt/nt_scratch_1223/nt444/store] [--only ...]
Output: ``cpu_run/<screen>.jsonl`` (the rows), ``cpu_run/summary.json`` and ``cpu_run/summary.txt``.
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--store", default="D:/Разобрать/nt/nt_scratch_1223/nt444/store")
ap.add_argument("--out", default=str(HERE / "cpu_run"))
ap.add_argument("--only", choices=["all", "screen", "defects"], default="all")
args = ap.parse_args()

import neural_trade  # noqa: E402,F401  (before tensorflow)
import tensorflow as tf  # noqa: E402
import yaml  # noqa: E402

from neural_trade.experiments import screen as S  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
SPEC_PATH = ROOT / "configs" / "screens" / "example_6h.yaml"
BASE = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
DEFECTS = {
    "nt444_defect_nll_outer_x1000": ({"LAMBDA_NLL_OUTER": 1000.0}, {"LR": [0.001], "BATCH_SIZE": [64]}),
    "nt444_defect_lr_x100": ({"LR": 0.1}, {"BATCH_SIZE": [64]}),
}


def spec_of(name=None, extra=None, axes=None):
    data = copy.deepcopy(BASE)
    if name is not None:
        data["name"] = name
        data["description"] = f"NT-444 criterion 3: example_6h's trial 8 with {extra}"
        data["overrides"].update(extra)
        data["grid"] = {"axes": axes}
        data["slices"] = BASE["slices"][:1]
        data["seeds"] = [0]
    return S.ScreenSpec.from_dict(data, source=SPEC_PATH, base_dir=SPEC_PATH.parent)


def row_line(r):
    h = r.get("health") or {}
    rule = h.get("clip_rule") or {}
    return (f"  trial {r['trial_index']:2d} {r['config_diff']} slice {r['data_end']} seed {r['seed']}: "
            f"passed {r['passed']}; larger group {h.get('clipped_share_larger_group')} (main "
            f"{h.get('clipped_share_main')}, indicator {h.get('clipped_share_indicator')}) of "
            f"{h.get('clip_judged_updates')} judged of {rule.get('updates')} updates; joint above clip "
            f"{h.get('joint_grad_norm_above_clip_share')}; reasons {r.get('reasons')}; notes {r.get('notes')}; "
            f"wall {r.get('wall_s', 0):.1f} s")


out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
print(f"TF {tf.__version__}  GPUs {len(tf.config.list_physical_devices('GPU'))}  store {args.store}", flush=True)
plan = []
if args.only in ("all", "screen"):
    plan.append(spec_of())
if args.only in ("all", "defects"):
    plan += [spec_of(name, extra, axes) for name, (extra, axes) in DEFECTS.items()]
# a later invocation (``--only``, or a resume after a stop: run_screen skips the trials already in the store) adds its
# screens to the summary instead of replacing it
summary_path = out / "summary.json"
summary = (json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists()
           else {"spec": SPEC_PATH.relative_to(ROOT).as_posix(), "screens": {}})
for spec in plan:
    t0 = time.perf_counter()
    report = S.run_screen(spec, store=args.store)
    rows = sorted(S.merge_results(args.store, spec.name), key=lambda r: r["trial_index"])
    (out / f"{spec.name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    every_row = S.ScreenReport(spec.name, report.results_path, report.n_trials)   # all rows, this call's and earlier
    for r in rows:
        every_row.count(r)
    summary["screens"][spec.name] = {
        "this_call": report.to_dict(), "this_call_line": report.summary_line(), "wall_s": time.perf_counter() - t0,
        "every_row": every_row.to_dict(), "every_row_line": every_row.summary_line(), "spec_hash": spec.spec_hash,
        "lines": [row_line(r) for r in rows],
        "rows": [{k: r.get(k) for k in ("trial_index", "config_diff", "data_end", "seed", "passed", "reasons", "notes",
                                        "unjudged_rules", "wall_s")}
                 | {k: (r.get("health") or {}).get(k) for k in (
                     "clipped_share_main", "clipped_share_indicator", "clipped_share_larger_group",
                     "clip_judged_updates", "joint_grad_norm_above_clip_share", "nonfinite_grad_steps", "finite")}
                 for r in rows]}
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    lines = []
    for name, s in summary["screens"].items():
        lines += [f"{name}: every row: {s['every_row_line']}", f"  (the last call: {s['this_call_line']})", *s["lines"]]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
sys.exit(0)
