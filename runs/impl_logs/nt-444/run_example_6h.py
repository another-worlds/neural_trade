"""NT-444 criterion 3: ``example_6h``'s 16 trials on the CPU under the new clip rule, then two injected defects that
must fail on the clip rule itself, in ONE process, one screen after another (the machine's night rules: one TensorFlow
process, ``NT_PREFLIGHT_WORKERS=1``, after ``gate.py --needs 6``).

The defects are trial 8's configuration (LR 1e-3, batch 64, slice 2025-10-20, seed 0) with one setting changed:

* ``LAMBDA_NLL_OUTER: 1000`` (the NLL term x1000; an outer multiplier, which the calibration leaves alone unless
  ``CALIB_OUTER``, so the x1000 survives it: ``LAMBDA_VAR`` x1000 would be clamped to ``CALIB_LAMBDA_MAX`` 20);
* ``LR: 0.1`` (the learning rate x100; the indicator LR follows it through ``INDICATOR_LR_MULT``).

Each runs as its own screen (the spec ``example_6h`` with ``name``, ``grid`` and the setting changed), through
``run_screen`` with the spec's own ``run`` (calibrated, 6 epochs, reused graph) and ``rules``.

``nt444_defect_lr_x100_finite`` is ``LR: 0.1`` again, under the lead's ruling of 2026-12-23 (the clip rule's denominator
is the finite judged updates): the first run's row (``nt444_defect_lr_x100``, the rule before the ruling) carries only
the trial's total of non-finite updates, not one per epoch, so it cannot be judged again from its counters.

``--plan a,b`` runs those screens in that order (instead of ``--only``). ``--stop-after HH:MM`` and ``--hard-stop HH:MM``
(local time) end the process between two trials: once a trial's row is written after ``--stop-after``, or at
``--hard-stop`` whatever runs (that trial's row is then not written; ``run_screen`` resumes it). The summary is written
first, with the screens' rows so far.

Usage (from the worktree root; the store is scratch, the rows and the summary are copied here):
  PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 NT_PREFLIGHT_WORKERS=1 \
      $PY runs/impl_logs/nt-444/run_example_6h.py [--store D:/Разобрать/nt/nt_scratch_1223/nt444/store] [--only ...]
Output: ``cpu_run/<screen>.jsonl`` (the rows), ``cpu_run/summary.json`` and ``cpu_run/summary.txt``.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--store", default="D:/Разобрать/nt/nt_scratch_1223/nt444/store")
ap.add_argument("--out", default=str(HERE / "cpu_run"))
ap.add_argument("--only", choices=["all", "screen", "defects"], default="all")
ap.add_argument("--plan", default=None, help="comma-separated screen names, run in this order (overrides --only)")
ap.add_argument("--stop-after", default=None, help="HH:MM: stop once a trial ends after this local time")
ap.add_argument("--hard-stop", default=None, help="HH:MM: stop at this local time whatever runs")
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
    "nt444_defect_lr_x100_finite": ({"LR": 0.1}, {"BATCH_SIZE": [64]}),   # again, under the ruling of 2026-12-23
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
            f"{h.get('clip_judged_updates')} judged ({h.get('clip_judged_nonfinite_updates')} of them non-finite; "
            f"None: a row before the ruling of 2026-12-23) of {rule.get('updates')} updates; not judged "
            f"{rule.get('not_judged')}; nonfinite_grad_steps {h.get('nonfinite_grad_steps')}; joint above clip "
            f"{h.get('joint_grad_norm_above_clip_share')}; reasons {r.get('reasons')}; notes {r.get('notes')}; "
            f"wall {r.get('wall_s', 0):.1f} s")


out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
print(f"TF {tf.__version__}  GPUs {len(tf.config.list_physical_devices('GPU'))}  store {args.store}", flush=True)
plan = []
if args.plan:
    plan = [spec_of() if name == "example_6h" else spec_of(name, *DEFECTS[name]) for name in args.plan.split(",")]
else:
    if args.only in ("all", "screen"):
        plan.append(spec_of())
    if args.only in ("all", "defects"):
        plan += [spec_of(name, extra, axes) for name, (extra, axes) in DEFECTS.items()]
# a later invocation (``--only``, or a resume after a stop: run_screen skips the trials already in the store) adds its
# screens to the summary instead of replacing it
summary_path = out / "summary.json"
summary = (json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists()
           else {"spec": SPEC_PATH.relative_to(ROOT).as_posix(), "screens": {}})
write_lock = threading.Lock()


def write_summary(spec, report, t0, stopped=None):
    with write_lock:
        rows = sorted(S.merge_results(args.store, spec.name), key=lambda r: r["trial_index"])
        (out / f"{spec.name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        every_row = S.ScreenReport(spec.name, "", len(S.build_trials(spec)))   # all rows, this call's and earlier
        for r in rows:
            every_row.count(r)
        summary["screens"][spec.name] = {
            "this_call": report.to_dict() if report else None,
            "this_call_line": report.summary_line() if report else f"stopped: {stopped}",
            "wall_s": time.perf_counter() - t0, "every_row": every_row.to_dict(),
            "every_row_line": every_row.summary_line(), "spec_hash": spec.spec_hash,
            "lines": [row_line(r) for r in rows],
            "rows": [{k: r.get(k) for k in ("trial_index", "config_diff", "data_end", "seed", "passed", "reasons", "notes",
                                            "unjudged_rules", "wall_s")}
                     | {k: (r.get("health") or {}).get(k) for k in (
                         "clipped_share_main", "clipped_share_indicator", "clipped_share_larger_group",
                         "clip_judged_updates", "clip_judged_nonfinite_updates", "joint_grad_norm_above_clip_share",
                         "nonfinite_grad_steps", "finite")}
                     for r in rows]}
        if stopped:
            summary["screens"][spec.name]["stopped"] = stopped
        summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        lines = []
        for name, s in summary["screens"].items():
            lines += [f"{name}: every row: {s['every_row_line']}", f"  (the last call: {s['this_call_line']})",
                      *s["lines"]]
        (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines), flush=True)


def at(hhmm):
    if not hhmm:
        return None
    h, m = (int(x) for x in hhmm.split(":"))
    return datetime.datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)


STOP_AFTER, HARD_STOP = at(args.stop_after), at(args.hard_stop)
current = {"spec": None, "t0": 0.0}


def n_rows(spec):
    d = Path(args.store) / "screens" / spec.name
    return sum(1 for f in d.glob("results*.jsonl") for line in open(f, encoding="utf-8") if line.strip())


def watch():
    """End the process between two trials (see the module docstring); the summary first."""
    seen = {}
    while True:
        time.sleep(5)
        spec = current["spec"]
        if spec is None:
            continue
        now = datetime.datetime.now()
        n = n_rows(spec)
        grew = spec.name in seen and n > seen[spec.name]
        seen[spec.name] = n
        why = None
        if STOP_AFTER and grew and now >= STOP_AFTER:
            why = f"a trial ended at {now:%H:%M:%S}, after --stop-after {args.stop_after}: stopped between two trials"
        elif HARD_STOP and now >= HARD_STOP:
            why = f"--hard-stop {args.hard_stop} reached at {now:%H:%M:%S}: the running trial left unrecorded"
        if why:
            print(f"STOP: {spec.name}: {why}", flush=True)
            write_summary(spec, None, current["t0"], stopped=why)
            os._exit(3)


if STOP_AFTER or HARD_STOP:
    threading.Thread(target=watch, daemon=True).start()
for spec in plan:
    t0 = time.perf_counter()
    current.update(spec=spec, t0=t0)
    report = S.run_screen(spec, store=args.store)
    write_summary(spec, report, t0)
sys.exit(0)
