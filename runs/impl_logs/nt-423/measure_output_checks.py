"""NT-423 criterion 1 (for the experimenter; GPU): what the screen's end-of-trial output checks (NT-358) cost per trial.

Runs ``configs/screens/example_6h.yaml`` (or ``--spec``) in four arms, each as its own screen in a scratch store:

  fresh_on     run.reuse_graph false (a new model per trial, ``_run_trial_light``), output checks on
  fresh_off    the same, with ``MONITOR_MODE: off`` (NT-423: the checks are skipped, no probe is built or run)
  grouped_on   run.reuse_graph true (trials of one structural group share one model, ``_TrialGroup``), checks on
  grouped_off  the same, checks off

``MONITOR_MODE`` changes nothing else in a screen trial (a screen builds no training monitor), so the arms differ only
by the checks. Every arm runs the same trials (``--max-trials`` of the spec's, in its order). ``--repeats R`` runs the
four arms R times, interleaved (fresh_on, fresh_off, grouped_on, grouped_off, fresh_on, ...), each repeat in its own
store, so a drift of the machine shows as a spread rather than as an arm difference.

Printed per arm (and written to ``--out`` as JSON):
  * ``wall_s``: each trial row's wall seconds (``run_trial``), mean and median;
  * ``checks_s``: the checks' own seconds (``health.output_checks.seconds``; on the fresh path it includes building
    and tracing the probe; on the grouped path the probe is built once per group outside it, inside ``score_s``);
  * ``score_s``: the trial's scoring seconds (direction AUC plus the checks, plus the group's probe build);
  * per-trial cost of the checks = mean wall(on) - mean wall(off), absolute and as a share of wall(off); the grouped
    arm's first trial of each group (it traces) is also shown apart from the rest.
The acceptance line (NT-423 criterion 1): if a fresh trial pays more than about 10%, the probe is built once per
process or shares the forward pass with ``_direction_auc``.

Usage:
  GPU (the measurement; one GPU job, the machine's GPU rules apply):
    PYTHONPATH=<tree>/src python runs/impl_logs/nt-423/measure_output_checks.py --store D:/.../nt423_measure \
        --repeats 3 --out runs/impl_logs/nt-423/measure_gpu.json
  CPU smoke (checks only that the script runs; not a measurement):
    CUDA_VISIBLE_DEVICES=-1 NT_PREFLIGHT_CENSUS=skip PYTHONPATH=<tree>/src python .../measure_output_checks.py \
        --store <scratch> --max-trials 2 --epochs 1 --max-seq 3000
  ``--max-seq`` must leave the spec's FOLD_INDEX (-2 in example_6h) a fold: with N_FOLDS 2 on the bundled file, 3000
  gives fold -2 a training block of 160 windows; 1500 leaves one usable fold and the first trial stops (NT-436). The
  script checks this before it trains (``check_folds``).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--spec", default=str(ROOT / "configs" / "screens" / "example_6h.yaml"))
ap.add_argument("--store", required=True, help="a scratch run store (outside the repo's runs/ for a real measurement)")
ap.add_argument("--max-trials", type=int, default=None, help="trials per arm (default: all of the spec's)")
ap.add_argument("--repeats", type=int, default=1)
ap.add_argument("--epochs", type=int, default=None, help="override run.epochs (CPU smoke only)")
ap.add_argument("--max-seq", type=int, default=None, help="override MAX_SEQUENCE_COUNT (CPU smoke only)")
ap.add_argument("--arms", default="fresh_on,fresh_off,grouped_on,grouped_off")
ap.add_argument("--out", default=None, help="JSON file for the per-trial numbers and the summary")
args = ap.parse_args()

import neural_trade  # noqa: E402,F401  (before tensorflow)
import tensorflow as tf  # noqa: E402
import yaml  # noqa: E402

from neural_trade.experiments.screen import ScreenSpec, merge_results, run_screen  # noqa: E402

ARMS = {"fresh_on": (False, True), "fresh_off": (False, False), "grouped_on": (True, True),
        "grouped_off": (True, False)}


def spec_for(arm: str, rep: int) -> ScreenSpec:
    reuse, checks_on = ARMS[arm]
    spec_path = Path(args.spec)
    data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    data["name"] = f"{data['name']}_nt423_{arm}_r{rep}"
    data.setdefault("overrides", {})
    data["run"] = dict(data.get("run") or {}, reuse_graph=reuse)
    if not checks_on:
        data["overrides"]["MONITOR_MODE"] = "off"
    if args.epochs is not None:
        data["run"]["epochs"] = int(args.epochs)
    if args.max_seq is not None:
        data["overrides"]["MAX_SEQUENCE_COUNT"] = int(args.max_seq)
    return ScreenSpec.from_dict(data, source=spec_path, base_dir=spec_path.parent)


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "?"


def summary(rows):
    walls = [float(r["wall_s"]) for r in rows]
    checks = [float(((r.get("health") or {}).get("output_checks") or {}).get("seconds") or 0.0) for r in rows]
    scores = [float((r.get("timings") or {}).get("score_s") or 0.0) for r in rows]
    skipped = sum(1 for r in rows if ((r.get("health") or {}).get("output_checks") or {}).get("skipped"))
    return {"n": len(rows), "wall_mean": statistics.fmean(walls) if walls else None,
            "wall_median": statistics.median(walls) if walls else None,
            "checks_mean": statistics.fmean(checks) if checks else None, "score_mean": statistics.fmean(scores)
            if scores else None, "n_skipped": skipped, "walls": walls, "checks": checks, "scores": scores}


def check_folds(spec: ScreenSpec) -> None:
    """Stop before any training when the overrides leave the spec's FOLD_INDEX no fold (NT-436)."""
    from neural_trade.experiments.dataset import data_layout
    from neural_trade.experiments.screen import build_trials

    cfg = build_trials(spec)[0].config
    n = data_layout(cfg).n_folds
    if not -n <= int(cfg.FOLD_INDEX) < n:
        sys.exit(f"--max-seq {args.max_seq}: the layout has {n} usable fold(s), FOLD_INDEX={cfg.FOLD_INDEX} needs more; "
                 "raise --max-seq (3000 keeps example_6h's two folds)")


arms = [a.strip() for a in args.arms.split(",") if a.strip()]
check_folds(spec_for(arms[0], 0))
print(f"git {git_head()}  TF {tf.__version__}  GPUs {len(tf.config.list_physical_devices('GPU'))}  "
      f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}  NT_PREFLIGHT_CENSUS="
      f"{os.environ.get('NT_PREFLIGHT_CENSUS')}", flush=True)
per_arm = {a: [] for a in arms}
for rep in range(args.repeats):
    for arm in arms:
        spec = spec_for(arm, rep)
        store = Path(args.store) / f"r{rep}"
        t0 = time.perf_counter()
        report = run_screen(spec, store=str(store), max_trials=args.max_trials)
        rows = sorted(merge_results(store=str(store), name=spec.name), key=lambda r: r["trial_index"])
        per_arm[arm].extend(rows)
        s = summary(rows)
        print(f"rep {rep} {arm:<12} trials {s['n']} (ran {report.ran}, skipped {report.skipped})  "
              f"wall mean {s['wall_mean']:.3f} s  checks mean {s['checks_mean']:.3f} s  score mean "
              f"{s['score_mean']:.3f} s  checks skipped {s['n_skipped']}  arm total {time.perf_counter() - t0:.1f} s",
              flush=True)

result = {"git": git_head(), "args": vars(args), "arms": {}}
print("\nper arm, all repeats:")
for arm in arms:
    s = summary(per_arm[arm])
    result["arms"][arm] = s
    print(f"  {arm:<12} n {s['n']:>3}  wall mean {s['wall_mean']:.3f}  median {s['wall_median']:.3f}  "
          f"checks mean {s['checks_mean']:.3f}  score mean {s['score_mean']:.3f}")
for path in ("fresh", "grouped"):
    on, off = result["arms"].get(f"{path}_on"), result["arms"].get(f"{path}_off")
    if not on or not off or not on["n"] or not off["n"]:
        continue
    cost = on["wall_mean"] - off["wall_mean"]
    share = cost / off["wall_mean"] if off["wall_mean"] else float("nan")
    result[f"{path}_cost_s"], result[f"{path}_cost_share"] = cost, share
    print(f"  {path}: output checks cost per trial {cost:+.3f} s = {share:+.1%} of a trial without them "
          f"(checks' own seconds {on['checks_mean']:.3f})")
for arm in ("grouped_on", "grouped_off"):   # a group's first trial traces (and, checks on, builds the probe)
    if per_arm.get(arm):
        print(f"  {arm}: score_s per trial, by trial index {[round(r['timings']['score_s'], 3) for r in per_arm[arm]]}")
print("acceptance (NT-423 criterion 1): a fresh trial paying more than about 10% calls for a probe built once per "
      "process or one forward pass shared with _direction_auc")
if args.out:
    Path(args.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("written", args.out)
sys.exit(0)
