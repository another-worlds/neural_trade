"""NT-434 (exploratory): the pre-clip gradient norm per training step of ``example_6h``'s trials, per optimizer group,
and which loss term carries it.

Each selected trial of the screen spec is run on the screen's own fresh light path (``screen.run_trial`` ->
``_run_trial_light``: the same data, model, calibration switch, preflight and ``fit`` as ``neural-trade screen`` with
``run.reuse_graph: false``). Three things are added at run time, in this script only (no ``src`` file changes):

* ``screen._GradNormSampler`` is replaced by a subclass that keeps, for EVERY training step (screens log every step,
  ``TRAIN_METRICS_EVERY: 1``): the combined pre-clip norm the screen's ``clipped_share`` reads (``grad_global_norm``),
  the step's training loss, both optimizers' learning rates and the two per-group norms below. The screen's own
  ``clipped_share`` (the row) is computed as before, by the parent class.
* ``CustomTrainModel._guard_and_clip`` is wrapped: after the original runs (its clip unchanged), the RAW gradients'
  global norm of each clip group (the network weights = "main", the learned-indicator logits = "indicator";
  ``train_step`` clips each group against ``GRAD_CLIP_NORM`` separately) is written to a variable the sampler reads.
  These are the norms the clip compares with ``GRAD_CLIP_NORM`` (on a finite step they equal the guarded ones).
* At the start of training and after each epoch, the loss is split into the terms the gradient probe uses
  (``CustomTrainModel._probe_term_values``) on one fixed training batch (the first ``BATCH_SIZE`` training windows in
  time order, read from the unshuffled tensor slices, so the training iterator and its shuffle are untouched), and
  each term's gradient norm per group (trunk, head, indicator, and main = trunk + head) is computed with
  ``training=False`` (no dropout draw, so the trial's own stochastic streams are untouched). The mask counters are
  restored afterwards, as the probe does.

Output: one JSON line per trial (``--out``), with the screen's row, the per-step records, the decompositions and the
applied loss weights. Analysis: ``analyse.py`` beside this file.

Runs on the code it was written for: a worktree based on 88bf4ddc, ``screen.py`` and ``custom_model.py`` as of c0e7c262
(REPORT, "Who and where"); not on NT-444's code, whose sampler takes ``clip_skip_updates``, which this subclass lacks.

Usage (GPU or CPU; ``NT_PREFLIGHT_CENSUS=skip`` skips the knob census, which a gradient measurement does not need):
  PYTHONPATH=<tree>/src NT_PREFLIGHT_CENSUS=skip python measure_grad_norms.py --out <file.jsonl> [--trials 0,1]
      [--calibrate true|false] [--set KEY=VALUE ...] [--decompose begin_end|every_epoch|none] [--tag name]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--spec", default=str(ROOT / "configs" / "screens" / "example_6h.yaml"))
ap.add_argument("--out", required=True)
ap.add_argument("--trials", default="all", help="comma-separated trial indices (build_trials order) or 'all'")
ap.add_argument("--calibrate", choices=["spec", "true", "false"], default="spec")
ap.add_argument("--set", action="append", default=[], help="KEY=VALUE override (YAML value), applied to every trial")
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--decompose", choices=["begin_end", "every_epoch", "none"], default="every_epoch")
ap.add_argument("--tag", default="")
args = ap.parse_args()

import numpy as np  # noqa: E402
import neural_trade  # noqa: E402,F401  (before tensorflow)
import tensorflow as tf  # noqa: E402
import yaml  # noqa: E402

from neural_trade.experiments import screen as S  # noqa: E402
from neural_trade.training import custom_model as CM  # noqa: E402

PRE = tf.Variable(tf.zeros([2], tf.float32), trainable=False, name="nt434_pre_clip_group_norms")
STASH: dict = {}

# ------------------------------------------------------------------ run-time additions (this script only)
_ORIG_GC = CM.CustomTrainModel._guard_and_clip


def _guard_and_clip_logged(self, grads, total_loss_val):
    out = _ORIG_GC(self, grads, total_loss_val)
    ids = self._indicator_var_ids
    nn = [g for g, v in zip(grads, self.trainable_variables) if g is not None and id(v) not in ids]
    ind = [g for g, v in zip(grads, self.trainable_variables) if g is not None and id(v) in ids]
    zero = tf.constant(0.0, tf.float32)
    PRE.assign(tf.stack([tf.cast(tf.linalg.global_norm(nn), tf.float32) if nn else zero,
                         tf.cast(tf.linalg.global_norm(ind), tf.float32) if ind else zero]))
    return out


CM.CustomTrainModel._guard_and_clip = _guard_and_clip_logged

_ORIG_PREP = S._prepare_trial_data


def _prepare_logged(cfg, cache):
    prepared = _ORIG_PREP(cfg, cache)
    STASH["prepared"] = prepared
    STASH["batch_size"] = int(cfg.BATCH_SIZE)
    return prepared


S._prepare_trial_data = _prepare_logged


def _fixed_train_batch():
    """The first BATCH_SIZE training windows in time order, from the tensor slices under the shuffle."""
    ds = STASH["prepared"].train_ds
    while "TensorSlice" not in type(ds).__name__:
        ds = ds._input_dataset   # Prefetch -> Batch -> Shuffle -> TensorSlice (data/datasets.py)
    return next(iter(ds.batch(STASH["batch_size"]).take(1)))


LAMBDA_NAMES = ("lambda_point", "lambda_dir", "lambda_dir_outer", "lambda_var", "lambda_nll_outer", "lambda_crps",
                "lambda_soft_ece", "lambda_coherence", "lambda_coherence_outer", "lambda_trend_outer",
                "lambda_extended_trend", "lambda_dir_align_outer", "lambda_vol", "lambda_t_perp", "lambda_casimir",
                "lambda_hd", "lambda_ife", "lambda_vac", "lambda_vac_overflow", "lambda_inter", "lambda_pnl")


def _float(v):
    try:
        return float(v.numpy()) if hasattr(v, "numpy") else float(v)
    except Exception:
        return None


def _lambdas(model):
    out = {}
    for n in LAMBDA_NAMES:
        try:
            out[n] = _float(getattr(model, n))
        except Exception:
            continue
    return out


def _decompose(model, batch, when):
    """Each probe term's gradient norm per variable group on ``batch`` (training=False), plus the total's."""
    t0 = time.perf_counter()
    x, y, lc, et = batch
    groups = model._probe_groups_of()
    all_vars = list(model.trainable_variables)
    gid = {g: {id(v) for v in vs} for g, vs in groups.items()}
    snap = {k: acc.snapshot() for k, acc in model._mask_counters.items()}
    with tf.GradientTape(persistent=True) as tape:
        y_pred_list = model(x, training=False)
        heads = CM.predictive_outputs_type(model.n_horizons)(*y_pred_list)
        y_pred_9 = y_pred_list[:3 * model.n_horizons]
        c = model.custom_loss(x, y, y_pred_9, lc, et, vacuum_overflow=heads.vacuum_overflow)
        terms = model._probe_term_values(c)
        total = tf.cast(c.total, tf.float32)
    values = {"total": float(total.numpy())}
    norms = {}
    for name, t in [("total", total)] + list(terms.items()):
        val = float(tf.cast(t, tf.float32).numpy())
        values[name] = val
        if name != "total" and (val == 0.0 or not math.isfinite(val)):
            continue
        grads = tape.gradient(tf.cast(t, tf.float32), all_vars, unconnected_gradients=tf.UnconnectedGradients.ZERO)
        per = {}
        sq = {g: 0.0 for g in groups}
        for g_, v in zip(grads, all_vars):
            gv = g_.values if isinstance(g_, tf.IndexedSlices) else g_
            s = float(tf.reduce_sum(tf.square(tf.cast(gv, tf.float32))).numpy())
            for gname in groups:
                if id(v) in gid[gname]:
                    sq[gname] += s
        for gname in groups:
            per[gname] = math.sqrt(sq[gname])
        per["main"] = math.sqrt(sq["trunk"] + sq["head"])
        norms[name] = per
    del tape
    for k, acc in model._mask_counters.items():
        acc.restore(snap[k])
    return {"when": when, "values": values, "grad_norms": norms, "seconds": time.perf_counter() - t0}


class LoggingSampler(S._GradNormSampler):
    def __init__(self, clip_norm, *, clip_skip_epochs=0):
        super().__init__(clip_norm, clip_skip_epochs=clip_skip_epochs)
        self.steps, self.decomps, self.lambdas = [], [], {}
        self._loss_prev = (0.0, 0.0)
        STASH["sampler"] = self

    def on_train_begin(self, logs=None):
        self.lambdas = _lambdas(self.model)
        if args.decompose != "none":
            STASH["batch"] = _fixed_train_batch()
            self.decomps.append(_decompose(self.model, STASH["batch"], "begin"))

    def on_epoch_begin(self, epoch, logs=None):
        super().on_epoch_begin(epoch, logs)
        self._loss_prev = (0.0, 0.0)

    def on_epoch_end(self, epoch, logs=None):
        # cross-check (added 2026-12-23 before the rest runs): the model's own per-group counters of this epoch
        # (train_step counts pre-clip norm > GRAD_CLIP_NORM on every step, NT-037; _EpochTrainLogs puts them in logs)
        self.epoch_counters = getattr(self, "epoch_counters", [])
        self.epoch_counters.append({"epoch": int(epoch), **{k: _float((logs or {}).get(k)) for k in (
            "grad_clip_steps_main", "grad_clip_steps_indicator", "grad_norm_max_main", "grad_norm_max_indicator")}})
        last = epoch == int(self.params.get("epochs", 0)) - 1
        if args.decompose == "every_epoch" or (args.decompose == "begin_end" and last):
            self.decomps.append(_decompose(self.model, STASH["batch"], f"after_epoch_{epoch}"))

    def on_train_batch_end(self, batch, logs=None):
        m = getattr(self.model, "_step_means", {}).get("grad_global_norm")
        pt, pc = self._prev_total, self._prev_count
        super().on_train_batch_end(batch, logs)
        rec = {"epoch": int(self._epoch), "batch": int(batch)}
        if m is not None:
            total, count = float(m.total.numpy()), float(m.count.numpy())
            rec["combined"] = (total - pt) / (count - pc) if count > pc else None
        lm = self.model._step_means.get("loss")
        if lm is not None:
            lt, lcnt = float(lm.total.numpy()), float(lm.count.numpy())
            plt_, plc = self._loss_prev
            rec["loss"] = (lt - plt_) / (lcnt - plc) if lcnt > plc else None
            self._loss_prev = (lt, lcnt)
        pre = PRE.numpy()
        rec["main"], rec["indicator"] = float(pre[0]), float(pre[1])
        rec["lr_main"] = _float(self.model.optimizer.learning_rate)
        ind_opt = getattr(self.model, "indicator_optimizer", None)
        rec["lr_indicator"] = _float(ind_opt.learning_rate) if ind_opt is not None else None
        self.steps.append(rec)


S._GradNormSampler = LoggingSampler

# ------------------------------------------------------------------ the trials
spec_path = Path(args.spec)
data = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
data["name"] = f"{data['name']}_nt434{('_' + args.tag) if args.tag else ''}"
data.setdefault("overrides", {})
for item in args.set:
    k, v = item.split("=", 1)
    data["overrides"][k.strip()] = yaml.safe_load(v)
data["run"] = dict(data.get("run") or {}, reuse_graph=False)
if args.calibrate != "spec":
    data["run"]["calibrate"] = args.calibrate == "true"
if args.epochs is not None:
    data["run"]["epochs"] = int(args.epochs)
spec = S.ScreenSpec.from_dict(data, source=spec_path, base_dir=spec_path.parent)
trials = S.build_trials(spec)
want = None if args.trials == "all" else {int(t) for t in args.trials.split(",")}
cache: dict = {}
print(f"TF {tf.__version__}  GPUs {len(tf.config.list_physical_devices('GPU'))}  calibrate {spec.run.calibrate}  "
      f"overrides {data['overrides']}  trials {sorted(want) if want else 'all'} of {len(trials)}", flush=True)
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
for trial in trials:
    if want is not None and trial.index not in want:
        continue
    STASH.pop("sampler", None)
    t0 = time.perf_counter()
    row = S.run_trial(trial, spec, cache)
    smp = STASH.get("sampler")
    rec = {"tag": args.tag, "trial_index": trial.index, "params": trial.params, "data_end": trial.data_end,
           "seed": trial.seed, "calibrate": bool(spec.run.calibrate), "overrides": data["overrides"],
           "clip_norm": float(trial.config.GRAD_CLIP_NORM), "batch_size": int(trial.config.BATCH_SIZE),
           "lr": float(trial.config.LR), "indicator_lr_mult": float(trial.config.INDICATOR_LR_MULT),
           "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
           "row": {k: row.get(k) for k in ("health", "timings", "passed", "reasons", "wall_s", "direction_auc")},
           "steps": smp.steps if smp else None, "decomps": smp.decomps if smp else None,
           "lambdas": smp.lambdas if smp else None, "epoch_counters": getattr(smp, "epoch_counters", None) if smp else None,
           "script_wall_s": time.perf_counter() - t0}
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=lambda o: None) + "\n")
    h = row.get("health") or {}
    steps = smp.steps if smp else []
    print(f"trial {trial.index} {trial.params} {trial.data_end} seed {trial.seed}: clipped_share {h.get('clipped_share')}"
          f" norm max {h.get('grad_global_norm_max')} mean {h.get('grad_global_norm_mean')}; steps {len(steps)}; "
          f"main med {np.median([s['main'] for s in steps]) if steps else None:.4g} ind med "
          f"{np.median([s['indicator'] for s in steps]) if steps else None:.4g}; passed {row.get('passed')} "
          f"{row.get('reasons')}; wall {time.perf_counter() - t0:.1f} s", flush=True)
sys.exit(0)
