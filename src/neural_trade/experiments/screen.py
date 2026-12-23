"""Screen mode (NT-088): mass, sub-30-second CPU/GPU trials over a grid/sample of Config fields.

Where ``scenario run`` (runner.py) trains one Config per (fold, seed) into its own run directory
with the full evaluation machinery (baselines, backtest, random null, stored predictions, a serving
bundle), a screen has none of that: it trains hundreds of tiny configurations (a 6-hour training
block is the reference size, ``docs/research/2026-09-29-screen-plan.md``) to find broken or unstable
math and hyperparameter regions, not to rank quality (level 1 of the plan; level 2 is the existing
``scenario run`` on survivors). A screen never writes a per-trial run directory by default: one JSON
line per trial in ``<store>/screens/<name>/results.jsonl`` is the whole record.

    neural-trade screen configs/screens/example_6h.yaml [--shard 0/3] [--store runs]

A screen spec (schema_version: 1)::

    name: example_6h
    base_config: ../default.yaml        # optional, like a scenario's base_config
    overrides: {MAX_SEQUENCE_COUNT: 4500, N_FOLDS: 2, VAL_FRACTION: 0.1, CAL_FRACTION: 0.1}
    grid:
      axes: {LR: [0.0001, 0.001], BATCH_SIZE: [64, 256]}
    sample:                             # optional, in addition to (not crossed with) the grid
      n: 20
      method: random                    # or lhs
      seed: 0
      space: {LAMBDA_HD: {low: 0.0, high: 1.0}, LR: {low: 0.0001, high: 0.01, log: true}}
    slices: ["2024-01-15T00:00:00", "2024-06-01T00:00:00"]   # DATA_END values (K volatility regimes)
    seeds: [0, 1]
    run: {calibrate: false, epochs: 3}
    rules: {finite: true, max_nonfinite_grad_steps: 0, max_clipped_share: 0.5,
            min_train_loss_drop: 0.01, max_term_share: 0.9}

Every ``(grid point or sample point) x slice x seed`` is one trial. Trials are trained through a
light internal path (not ``train_and_evaluate``, which also fits the post-hoc calibration pipeline
and, for a run context, writes a serving bundle): data loaded and prepared, AND its sliding windows
built (``DataProcessor.build_windows``, the part that loops every bar), ONCE per data key per
process (the cache is keyed by :func:`neural_trade.experiments.dataset.data_key`, which already
covers every Config field that can change the prepared bars or the windows, DATA_END included), a
real ``CustomTrainModel`` trained for the spec's ``run.epochs``, no checkpoints, no baselines, no
backtest, no random null, no stored predictions, no serving bundle. Only the fold split, target
scaling and window normalisation (``DataProcessor.prepare_datasets_from_windows``, cheap: no per-bar
loop) run per trial, since fields outside the data key (N_FOLDS, VAL_FRACTION, CAL_FRACTION,
WINDOW_NORMALIZER, FOLD_INDEX, BATCH_SIZE, ...) may still vary trial to trial. ``run.calibrate``
switches the pre-training loss-weight calibration pass (``training.lambda_calibration.calibrate_loss_weights``)
on or off, same as a scenario's ``run.calibrate``.

Every trial runs the training preflight before its first step (NT-338, D-074; ``training/preflight.py``), as
``train_and_evaluate`` does: the effective-configuration check (the trial's requested Config against what its model
and optimizers hold, after calibration and ``ABLATE_LAMBDAS``; in a reused-graph group this checks the per-trial reset)
and the knob census (cached, and shared by the trials that differ only in continuous values: about one cold census per
structural group). The mathematics at initialisation (NT-326) are not run: see :data:`SCREEN_MATHS_SKIPPED`. The row's
``preflight`` holds the outcome. Under ``PREFLIGHT: block`` (the default) a violation stops the trial before training:
its row is ``passed: false`` with the findings as reasons and no health numbers; under ``warn`` it trains and the row
fails with the same reasons. A row whose census the machine stopped (``preflight.infrastructure_error``, NT-365) is not
recorded as done: a resume runs the trial again and its new row replaces the old one (NT-401).

Health numbers (all finite, ``nonfinite_grad_steps``, each clip group's clipped share, the joint gradient norm's
telemetry, the training loss's first-to-last-epoch drop, the final validation loss, and each loss term's share of the
final total) come from the same per-epoch aggregates ``CustomTrainModel`` already exposes in ``history.history``
(``training/custom_model.py``'s ``_EpochTrainLogs``), plus a small per-batch sampler (:class:`_GradNormSampler`) for
what epoch aggregates alone cannot give. Pre-registered ``rules:`` in the spec turn the health numbers into a pass/fail
with reasons.

The clip rule (``max_clipped_share``, NT-444). ``CustomTrainModel`` clips two groups of gradients separately, the
network weights ("main") and the indicator logits ("indicator"), each by its own global norm against
``GRAD_CLIP_NORM``, and counts per group the updates whose pre-clip norm was ABOVE the clip
(``grad_clip_steps_main`` / ``grad_clip_steps_indicator``, every update, logged or not; at equality
``tf.clip_by_global_norm`` changes nothing). The rule judges ``health.clipped_share_larger_group``: the larger of the
two groups' shares of the judged updates, and fails a trial when it is above ``max_clipped_share``. The counters are
per epoch, so the share of updates on which EITHER group was scaled down (their union) is not known: the larger share is
a lower bound of it, and ``health.clip_rule`` says so. The judged updates are every update after the first
``rules.clip_skip_updates`` (default :data:`DEFAULT_CLIP_SKIP_UPDATES`; an explicit ``rules.clip_skip_epochs`` skips
whole epochs instead). The shares are of the finite judged updates: the judged updates minus the judged non-finite ones
(the history's ``nonfinite_grad_steps``; the lead's ruling of 2026-12-23). A non-finite update has no norm to compare
with the clip (the guard zeroes its gradients, so the model never counts it clipped), and ``max_nonfinite_grad_steps``
already judges it; counted as "not clipped" it would let the worst trial pass this rule. The row keeps both numbers
(``health.clip_judged_updates``, ``health.clip_judged_nonfinite_updates``). A trial with no finite judged update, or
whose counters cannot be read, is not judged on this rule: its share is ``null``, its row's ``notes`` and
``unjudged_rules`` say so, and :class:`ScreenReport` counts it apart from the passed trials. Before NT-444 the rule judged the joint norm of both groups at or above the clip, which nothing clips; the
joint norm stays in the row as telemetry (``joint_grad_norm_*``), and :func:`clip_fields` reads a stored row of either
kind under one set of names.

Two rules apply even when a spec does not name them (a spec turns them off explicitly):

* ``max_masked_steps`` (NT-390; default 0, ``null`` turns it off): the most training steps (or validation batches)
  any one non-finite guard site of the loss may mask (``losses.functions._finite_or_zero``; its counters are the
  history's ``masked_<site>`` / ``val_masked_<site>``, counted on every step whatever ``TRAIN_METRICS_EVERY`` is).
  Without it a masked training step failed a trial only when its NaN reached a logged step mean, so the verdict
  depended on ``TRAIN_METRICS_EVERY``; since NT-387 a masked CRPS or soft-ECE step leaves the step means finite (the
  term counts 0, as it entered the total), so this rule is what fails it. ``health.masked_steps`` /
  ``health.val_masked_steps`` hold the counts per site.
* ``output_checks`` (NT-358; default true): at the trial's end one forward pass over the first ``probe_samples``
  validation windows measures the spread of P(up), sigma against the target's spread and the Bi-GRU saturation
  (``training.monitor.output_probe_stats``, the monitor's own probe), and judges them with the detectors
  :data:`OUTPUT_DETECTORS` of the thresholds file the trial's ``Config.MONITOR_THRESHOLDS`` names, at their
  thresholds for the trial's layout. A detector that fires fails the trial, whatever its severity in the file (a
  collapsed head is a broken trial for a screen). ``health.output_checks`` holds the statistics, each detector's
  value and threshold, and the seconds it took. Never on the per-step path (D-018). The checks follow the monitor's
  own off switches (NT-423): under ``MONITOR_MODE: off`` or a thresholds file with ``enabled: false`` they do not run,
  ``health.output_checks.skipped`` says why and the row's ``notes`` repeat it; ``MONITOR_MODE: soft`` judges as
  ``on``. With the rule on, a trained trial whose health has no ``output_checks`` record (a custom ``trainer=``) is
  noted in ``notes`` too, never passed silently.

Resumable: a trial's key (a hash of its exact Config values,
:func:`neural_trade.experiments.scenario.config_hash`) already present in its results file skips it.
``--shard i/N`` runs trial index ``j`` only when ``j % N == i``: the shards are disjoint and their
union is every trial, so ``N`` processes (NT-035's 3-process ceiling) split a screen without locking
any cell. Each shard writes its OWN file, ``results.shard-{i}-of-{N}.jsonl`` (0-indexed), so
concurrent processes never append to the same file; :func:`merge_results` reads every shard file
(and a plain ``results.jsonl`` from an unsharded run, if present) back together for resumability
checks and for reporting total progress across shards.

A non-finite health number (an extreme LAMBDA_* blowing up training) is written to the JSONL row as
``null`` (never as a raw NaN/Infinity, which ``json.dumps(allow_nan=False)`` would refuse to
serialise and so leave the trial unrecorded and unresumable): see :func:`_sanitize_nonfinite`. Such a
trial is always recorded ``passed: false``, regardless of the spec's ``rules:``, with a reason naming
the non-finite field(s).
"""
from __future__ import annotations

import itertools
import json
import logging
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf

from neural_trade.core.config import STORED_CONFIG_FILL, Config
from neural_trade.core.exceptions import InvalidConfigurationError
from neural_trade.core.horizons import keys_for
from neural_trade.data.variance_context import context_size
from neural_trade.experiments.dataset import data_key
from neural_trade.experiments.scenario import config_hash, short_hash

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
RESULTS_FILE = "results.jsonl"
HORIZONS = ("h0", "h1", "h2")

TOP_KEYS = ("schema_version", "name", "description", "base_config", "overrides", "grid", "sample",
           "slices", "seeds", "run", "rules")
GRID_KEYS = ("axes",)
SAMPLE_KEYS = ("n", "method", "seed", "space")
SAMPLE_SPACE_KEYS = ("low", "high", "log")
SAMPLE_METHODS = ("random", "lhs")
RUN_KEYS = ("calibrate", "epochs", "reuse_graph")
RULE_KEYS = ("finite", "max_nonfinite_grad_steps", "max_clipped_share", "min_train_loss_drop", "max_term_share",
            "clip_skip_epochs", "clip_skip_updates", "max_masked_steps", "output_checks")
#: NT-444: the opening training updates the clip rule (``max_clipped_share``) does not judge when a spec sets neither
#: ``rules.clip_skip_updates`` nor ``rules.clip_skip_epochs``. Derived, by a rule stated before the count, from NT-434's
#: per-step records of ``example_6h``'s calibrated CPU trials (``runs/impl_logs/nt-444/skip_updates.py`` and its
#: output): the smallest N such that at every update after the first N at most half of the trials had a group above
#: the clip (the rule's threshold, 0.5). Update 6 (the short last batch of the first epoch at batch 64) still had 4 of
#: 5; from update 7 on at most 1 of 5.
DEFAULT_CLIP_SKIP_UPDATES = 6
#: NT-444: the gradient groups ``CustomTrainModel`` clips separately and counts (``grad_clip_steps_<group>``)
CLIP_GROUPS = ("main", "indicator")
#: NT-444: what the clip rule judges, in words, written into every new row's ``health.clip_rule``
CLIP_SHARE_BOUND = ("the larger of the two groups' shares of the finite judged updates whose pre-clip norm was above "
                    "GRAD_CLIP_NORM: a lower bound of the share of finite judged updates on which either group was "
                    "scaled down")
#: NT-444 (the lead's ruling of 2026-12-23): the clip rule's denominator, in words, written beside the statement
CLIP_SHARE_DENOMINATOR = ("the finite judged updates: the judged updates (clip_judged_updates) minus the judged "
                          "non-finite ones (clip_judged_nonfinite_updates, from nonfinite_grad_steps); a non-finite "
                          "update has no norm to compare with the clip, and max_nonfinite_grad_steps judges it")
#: NT-444: the names a row's joint-norm telemetry had before NT-444 (the old ``clipped_share`` was the rule's value,
#: with ``>=``) and has since. :func:`clip_fields` reads a stored row under the new names.
JOINT_NORM_RENAMES = {"clipped_share": "joint_grad_norm_above_clip_share",
                      "grad_global_norm_max": "joint_grad_norm_max",
                      "grad_global_norm_mean": "joint_grad_norm_mean"}
#: NT-390: ``rules.max_masked_steps`` when a spec does not set it (``null`` in the spec turns the rule off)
DEFAULT_MAX_MASKED_STEPS = 0
#: NT-358: the monitor's output detectors a screen judges at each trial's end (``rules.output_checks``, default true)
OUTPUT_DETECTORS = ("p_up_constant", "sigma_collapse", "sigma_explode", "gru_saturation")

# Continuous Config fields (NT-092 phase 2): read from a live tf.Variable (or a Keras optimizer
# hyperparameter, which becomes one after the optimizer's first use) at every training step, so
# changing one between trials never needs a new trace. Trials in one screen that differ ONLY in these
# fields (plus SEED, DATA_END and EPOCHS, which never affect the graph - see _STRUCTURAL_IGNORE) share
# one structural group and reuse the group's compiled train/test step (_TrialGroup). Every other
# Config field is structural: changing it retraces (a new group).
#
#   field                  | read from, at run time
#   -----------------------|----------------------------------------------------------------------
#   LR                     | Keras Optimizer hyper `learning_rate` (a backing tf.Variable created on
#                          | first use, training/optim.py:build_optimizers; set via `optimizer.
#                          | learning_rate = ...`, which assigns the variable, docs/RUNBOOK.md).
#   ADAM_BETA1/2           | same Keras hyper mechanism, `optimizer.beta_1` / `beta_2`.
#   INDICATOR_LR_MULT      | the indicator optimizer's own `learning_rate` hyper (LR * this,
#                          | training/optim.py:build_indicator_optimizer); reset directly, not by
#                          | rebuilding the optimizer.
#   GRAD_CLIP_NORM         | `CustomTrainModel.grad_clip_norm` (training/custom_model.py), a
#                          | tf.Variable; train_step's clip-or-not branch is a graph-safe `tf.cond`
#                          | on this Variable's value, not a Python `if`, so 0 <-> nonzero is also
#                          | continuous.
#   LAMBDA_SHORT/POINT/LONG/EXTENDED_TREND/DIR/VAR/VOL/CRPS/SOFT_ECE/T_PERP/CASIMIR/HD/IFE/
#   VAC_OVERFLOW/PNL       | `model.lambda_<key>` properties (training/lambdas.py), tf.Variables.
#   LAMBDA_TREND_OUTER/DIR_OUTER/NLL_OUTER/COHERENCE
#                          | the same lambdas.py properties, added by NT-092 (outer multipliers that
#                          | were plain Python floats before).
#
# NOT continuous, despite being tunable weights or hyperparameters (each is read as a plain Python
# value baked into the graph at trace time, in a file outside this item's area, so changing it forces
# a retrace / a new structural group):
#   LAMBDA_VAC, LAMBDA_DIR_ALIGN, LAMBDA_INTER  - read via `model.config.LAMBDA_*` inside
#       losses/functions.py (tf.constant(...) at trace time); LAMBDA_DIR_ALIGN_OUTER additionally
#       gates a Python `if` that skips the op entirely when it is 0 (functions.py:675).
#   INDICATOR_GRAD_MULT    - read at layer-build time, models/layers/learnable_indicators.py.
#   ABLATE_LAMBDAS         - applied once via `lambdas.ablate(...)` outside train_step; a different
#       list of ablated names is a different loss-term on/off structure, kept structural for
#       simplicity even where every named field happens to be variable-backed.
CONTINUOUS_FIELDS = (
    "LR", "ADAM_BETA1", "ADAM_BETA2", "GRAD_CLIP_NORM", "INDICATOR_LR_MULT",
    "LAMBDA_SHORT", "LAMBDA_POINT", "LAMBDA_LONG", "LAMBDA_EXTENDED_TREND", "LAMBDA_DIR", "LAMBDA_VAR",
    "LAMBDA_VOL", "LAMBDA_CRPS", "LAMBDA_SOFT_ECE", "LAMBDA_T_PERP", "LAMBDA_CASIMIR", "LAMBDA_HD",
    "LAMBDA_IFE", "LAMBDA_VAC_OVERFLOW", "LAMBDA_PNL",
    "LAMBDA_TREND_OUTER", "LAMBDA_DIR_OUTER", "LAMBDA_NLL_OUTER", "LAMBDA_COHERENCE",
    "LAMBDA_UNSIGNED",   # NT-320: a tf.Variable too, only on a model with the unsigned head
)
# Fields that never affect the traced graph at all (not because they are variables, but because they
# are consumed entirely outside train_step/test_step): the seed only picks initial weights and RNG
# streams (reset per trial, see _reset_group_trial), DATA_END only picks which rows are loaded
# (handled by the data/window cache, keyed separately by data_key()), and EPOCHS only controls how
# many times `fit()` is called.
_STRUCTURAL_IGNORE = frozenset(CONTINUOUS_FIELDS) | {"SEED", "DATA_END", "EPOCHS",
                                                     "SEEDED_STOCHASTIC_LAYERS"}

#: Why a screen trial's preflight leaves out the mathematics at initialisation (NT-326), recorded in every row's
#: ``preflight.maths_skipped`` (NT-338). They are measured at each configuration's exact values, in two CPU subprocesses
#: of about 25-35 s at the reference config (the default.yaml census of 2026-12-04, runs/impl_logs/nt-338/), about a
#: screen trial's own training time, and a screen's trials vary continuous values, so each trial would pay them.
SCREEN_MATHS_SKIPPED = ("not run in a screen trial: the mathematics at initialisation (NT-326) are measured at each "
                        "configuration's exact values, about 25-35 s of CPU at the reference config, about a screen "
                        "trial's own training time, and a screen varies those values from trial to trial; the "
                        "effective-configuration check and the knob census ran (NT-338)")


def structural_key(cfg: Config) -> str:
    """The hash of every Config field EXCEPT the continuous ones and SEED/DATA_END/EPOCHS (see
    CONTINUOUS_FIELDS and _STRUCTURAL_IGNORE above). Two trials with the same structural_key build the
    exact same graph (same shapes, same Python-level branches) and so can share one _TrialGroup."""
    return short_hash({k: v for k, v in cfg.to_dict().items() if k not in _STRUCTURAL_IGNORE})
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")

# The final-epoch loss-term keys CustomTrainModel logs (training/custom_model.py:_update_diagnostics),
# read from history.history to compute each term's share of the final total loss.
LOSS_TERM_KEYS = ("point_loss", "trend_loss", "dir_loss", "nll_loss", "crps_loss", "soft_ece_loss",
                  "reg_loss", "inter_reg", "vol_loss", "t_perp_loss", "casimir_loss", "vac_loss",
                  "hd_loss", "ife_loss", "vac_overflow_loss", "pnl_val",  # pnl_val: pnl_utility (NT-087), logged lambda-weighted
                  "unsigned_loss")  # NT-320: the unsigned head's BCEs, logged raw (only with the head)


class ScreenError(InvalidConfigurationError):
    """A screen spec is malformed or names an invalid configuration (a ValueError)."""


# ------------------------------------------------------------------ the spec
@dataclass
class RunOptions:
    calibrate: bool = True
    epochs: Optional[int] = None
    # NT-092 phase 2: group trials by structural_key() and reuse one traced graph (_TrialGroup) per
    # group, resetting weights/optimizer state/continuous hyperparameters between trials. `false` runs
    # every trial through the original fresh-model-per-trial path (kept as the reference: a spec can
    # ask for it to reproduce phase-1 numbers exactly, or for a direct fresh-vs-reused comparison).
    reuse_graph: bool = True


@dataclass
class ScreenSpec:
    name: str
    schema_version: int = SCHEMA_VERSION
    description: str = ""
    base_config: Optional[str] = None
    overrides: Dict[str, Any] = field(default_factory=dict)
    axes: Dict[str, List[Any]] = field(default_factory=dict)
    sample: Optional[Dict[str, Any]] = None
    slices: List[Optional[str]] = field(default_factory=lambda: [None])
    seeds: List[int] = field(default_factory=lambda: [0])
    run: RunOptions = field(default_factory=RunOptions)
    rules: Dict[str, Any] = field(default_factory=dict)
    source: Optional[Path] = None
    base_dir: Optional[Path] = None

    @classmethod
    def from_yaml(cls, path) -> "ScreenSpec":
        import yaml

        path = Path(path)
        if not path.is_file():
            raise ScreenError(f"screen spec {path} does not exist")
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ScreenError(f"screen spec {path}: not valid YAML: {exc}") from exc
        return cls.from_dict(data, source=path, base_dir=path.parent)

    @classmethod
    def from_dict(cls, data: Any, *, source=None, base_dir=None) -> "ScreenSpec":
        where = str(source) if source is not None else "screen spec"

        def bad(msg: str):
            raise ScreenError(f"{where}: {msg}")

        if not isinstance(data, Mapping):
            bad("expected a mapping of screen keys")
        _refuse_unknown(data, TOP_KEYS, "", bad)
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            bad(f"schema_version must be {SCHEMA_VERSION}, got {version!r}")
        name = data.get("name")
        if not isinstance(name, str) or not NAME_RE.match(name):
            bad(f"name must be 1-48 characters of letters, digits, '.', '_' or '-' (a directory name), got {name!r}")
        description = data.get("description") or ""
        base = data.get("base_config")
        if base is not None and not isinstance(base, str):
            bad(f"base_config must be a path string, got {base!r}")
        overrides = _mapping(data.get("overrides"), "overrides", bad)
        grid = _mapping(data.get("grid"), "grid", bad)
        _refuse_unknown(grid, GRID_KEYS, "grid.", bad)
        axes = _mapping(grid.get("axes"), "grid.axes", bad)
        for axis, values in axes.items():
            if not isinstance(values, list) or not values:
                bad(f"grid.axes.{axis} must be a non-empty list of values")
        sample = data.get("sample")
        if sample is not None:
            sample = _mapping(sample, "sample", bad)
            _refuse_unknown(sample, SAMPLE_KEYS, "sample.", bad)
            if not isinstance(sample.get("n"), int) or sample.get("n") <= 0:
                bad(f"sample.n must be a positive integer, got {sample.get('n')!r}")
            method = sample.get("method", "random")
            if method not in SAMPLE_METHODS:
                bad(f"sample.method must be one of {SAMPLE_METHODS}, got {method!r}")
            space = _mapping(sample.get("space"), "sample.space", bad)
            if not space:
                bad("sample.space must be a non-empty mapping of field -> {low, high[, log]}")
            for fname, s in space.items():
                s = _mapping(s, f"sample.space.{fname}", bad)
                _refuse_unknown(s, SAMPLE_SPACE_KEYS, f"sample.space.{fname}.", bad)
                if "low" not in s or "high" not in s:
                    bad(f"sample.space.{fname} needs explicit 'low' and 'high' bounds")
                if float(s["low"]) >= float(s["high"]):
                    bad(f"sample.space.{fname}: low must be < high, got {s}")
            sample = {**sample, "space": space, "method": method, "seed": int(sample.get("seed", 0))}
        slices_raw = data.get("slices")
        if slices_raw is None:
            slices: List[Optional[str]] = [None]
        else:
            if not isinstance(slices_raw, list) or not slices_raw:
                bad(f"slices must be a non-empty list of timestamps (or null), got {slices_raw!r}")
            slices = [None if v is None else str(v) for v in slices_raw]
        seeds = data.get("seeds", [0])
        if not isinstance(seeds, list) or not seeds or any(isinstance(s, bool) or not isinstance(s, int)
                                                            for s in seeds):
            bad(f"seeds must be a non-empty list of integers, got {seeds!r}")
        raw_run = _mapping(data.get("run"), "run", bad)
        _refuse_unknown(raw_run, RUN_KEYS, "run.", bad)
        if "calibrate" in raw_run and not isinstance(raw_run["calibrate"], bool):
            bad(f"run.calibrate must be true or false, got {raw_run['calibrate']!r}")
        if "epochs" in raw_run and raw_run["epochs"] is not None and (
                isinstance(raw_run["epochs"], bool) or not isinstance(raw_run["epochs"], int) or raw_run["epochs"] < 1):
            bad(f"run.epochs must be a positive integer or null, got {raw_run['epochs']!r}")
        if "reuse_graph" in raw_run and not isinstance(raw_run["reuse_graph"], bool):
            bad(f"run.reuse_graph must be true or false, got {raw_run['reuse_graph']!r}")
        rules = _mapping(data.get("rules"), "rules", bad)
        _refuse_unknown(rules, RULE_KEYS, "rules.", bad)
        for skip_key in ("clip_skip_epochs", "clip_skip_updates"):
            if skip_key in rules and (isinstance(rules[skip_key], bool) or not isinstance(rules[skip_key], int)
                                      or rules[skip_key] < 0):
                bad(f"rules.{skip_key} must be a non-negative integer, got {rules[skip_key]!r}")
        if "clip_skip_epochs" in rules and "clip_skip_updates" in rules:
            bad("rules.clip_skip_epochs and rules.clip_skip_updates are two units of one skip: set one of them")
        if "max_masked_steps" in rules and rules["max_masked_steps"] is not None and (
                isinstance(rules["max_masked_steps"], bool) or not isinstance(rules["max_masked_steps"], int)
                or rules["max_masked_steps"] < 0):
            bad(f"rules.max_masked_steps must be a non-negative integer or null, got {rules['max_masked_steps']!r}")
        if "output_checks" in rules and not isinstance(rules["output_checks"], bool):
            bad(f"rules.output_checks must be true or false, got {rules['output_checks']!r}")
        return cls(name=name, schema_version=version, description=description, base_config=base,
                   overrides=overrides, axes=axes, sample=sample, slices=slices, seeds=[int(s) for s in seeds],
                   run=RunOptions(**raw_run), rules=rules,
                   source=Path(source) if source is not None else None,
                   base_dir=Path(base_dir) if base_dir is not None else None)

    # -------------------------------------------------------------- views
    def where(self) -> str:
        return str(self.source) if self.source is not None else f"screen {self.name!r}"

    def to_dict(self) -> Dict[str, Any]:
        return {"schema_version": self.schema_version, "name": self.name, "description": self.description,
                "base_config": self.base_config, "overrides": self.overrides, "grid": {"axes": self.axes},
                "sample": self.sample, "slices": list(self.slices), "seeds": list(self.seeds),
                "run": {"calibrate": self.run.calibrate, "epochs": self.run.epochs}, "rules": dict(self.rules)}

    @property
    def spec_hash(self) -> str:
        return short_hash(self.to_dict())

    @property
    def clip_skip_epochs(self) -> int:
        """The explicit ``rules.clip_skip_epochs``, or 0 when the spec does not set it: since NT-444 the default skip
        is counted in updates (:meth:`clip_skip`)."""
        return int(self.rules.get("clip_skip_epochs", 0))

    def effective_clip_skip_epochs(self, epochs: int) -> int:
        """The whole epochs the clip rule skips in a trial of ``epochs`` epochs: the explicit ``rules.clip_skip_epochs``
        (:meth:`base` and :func:`_check_min_epochs_per_trial` refuse one that leaves no epoch), else 0, the skip being
        counted in updates (:meth:`clip_skip`). Before NT-444 an unset skip meant 1 epoch, clamped to ``epochs - 1``,
        so a one-epoch screen judged its opening updates; it now judges the updates after the first
        :data:`DEFAULT_CLIP_SKIP_UPDATES`, or nothing (the row says so)."""
        return self.clip_skip_epochs

    def clip_skip(self) -> Tuple[str, int]:
        """The clip rule's skip as ``(unit, n)``: ``("epochs", n)`` for an explicit ``rules.clip_skip_epochs``, else
        ``("updates", n)`` with ``rules.clip_skip_updates`` or :data:`DEFAULT_CLIP_SKIP_UPDATES` (NT-444)."""
        if "clip_skip_epochs" in self.rules:
            return "epochs", int(self.rules["clip_skip_epochs"])
        return "updates", int(self.rules.get("clip_skip_updates", DEFAULT_CLIP_SKIP_UPDATES))

    def base(self) -> Config:
        """The base Config with the spec-wide overrides and ``run.epochs`` applied (validated)."""
        if self.base_config is None:
            cfg = Config()
        else:
            path = Path(self.base_config)
            if not path.is_absolute() and self.base_dir is not None:
                path = self.base_dir / path
            if not path.is_file():
                raise ScreenError(f"{self.where()}: base_config {self.base_config!r} not found (looked at {path})")
            cfg = _step(lambda: Config.from_yaml(path), f"base_config {self.base_config}", self.where())
        overrides = dict(self.overrides)
        if self.run.epochs is not None:
            overrides["EPOCHS"] = int(self.run.epochs)
        self._check_fields(overrides, "overrides")
        self._check_fields({a: None for a in self.axes}, "grid.axes")
        if self.sample:
            self._check_fields({f: None for f in self.sample["space"]}, "sample.space")
            self._check_sample_bounds()
        base_cfg = _step(lambda: cfg.override(**overrides), "overrides", self.where())
        # Force SEEDED_STOCHASTIC_LAYERS on for every screen trial (QA repair round 1, P1):
        # dropout and the vacuum noise layer must draw from a resettable generator, or a reused
        # trial's stochastic draws continue the previous trial's stream instead of its own seed
        # (training/reset.py's module doc). Applied AFTER the spec's own overrides, so a spec cannot
        # accidentally (or deliberately) turn this back off; it never affects the normal training
        # path (scenario run never sets it, default False).
        base_cfg = base_cfg.copy(SEEDED_STOCHASTIC_LAYERS=True)
        # min_epochs guard (NT-092 acceptance 5): clip_skip_epochs excludes an entire epoch's updates
        # from the clip rule; with clip_skip_epochs >= EPOCHS every trial's clipped share would be
        # computed over ZERO updates (None, never a real pass/fail signal). Only an EXPLICIT
        # rules.clip_skip_epochs is refused this way. The default skip is counted in updates (NT-444,
        # clip_skip); a trial with no update after it is not judged on the clip rule and its row says so.
        if "clip_skip_epochs" in self.rules and self.clip_skip_epochs >= int(base_cfg.EPOCHS):
            raise ScreenError(f"{self.where()}: rules.clip_skip_epochs={self.clip_skip_epochs} must be less than "
                              f"EPOCHS={int(base_cfg.EPOCHS)} (min_epochs guard: otherwise no epoch is ever scored)")
        return base_cfg

    def _check_sample_bounds(self) -> None:
        """(P3, D-020-adjacent robustness) ``sample.space`` bounds must be sane BEFORE any drawing
        happens: ``log: true`` needs ``low > 0`` (``math.log`` of a non-positive number is a cryptic
        ``ValueError`` deep inside ``_draw``/``_lhs``, not a clear spec error), and ``low``/``high``
        must fall inside the Config field's own declared range (:meth:`Config.field_specs`), so a
        sample never draws a value ``Config.override`` would refuse mid-run."""
        specs = Config.field_specs()
        for fname, s in self.sample["space"].items():
            spec = specs.get(fname)
            if spec is None:
                continue  # unknown field: already refused by _check_fields above
            low, high = float(s["low"]), float(s["high"])
            if s.get("log") and low <= 0:
                raise ScreenError(f"{self.where()}: sample.space.{fname}: log sampling needs low > 0, "
                                  f"got low={low!r}")
            for bound_name, bound in (("low", low), ("high", high)):
                msg = spec.check(bound)
                if msg is not None:
                    raise ScreenError(f"{self.where()}: sample.space.{fname}.{bound_name}={bound!r} is "
                                      f"outside {fname}'s valid range {spec.range_text()}")

    def _check_fields(self, overrides: Mapping[str, Any], where: str) -> None:
        names = set(Config.field_names())
        unknown = [k for k in overrides if k not in names]
        if unknown:
            import difflib

            hints = {k: difflib.get_close_matches(k, names, n=3) for k in unknown}
            raise ScreenError(f"{self.where()}: {where}: unknown Config field(s): " + "; ".join(
                k + (f" (did you mean {', '.join(v)}?)" if v else "") for k, v in hints.items()))


def _refuse_unknown(data: Mapping[str, Any], known, prefix: str, bad) -> None:
    unknown = [k for k in data if k not in known]
    if unknown:
        bad(f"unknown key(s) {', '.join(prefix + str(k) for k in unknown)}; known: "
            f"{', '.join(prefix + k for k in known)}")


def _mapping(value: Any, where: str, bad) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        bad(f"{where} must be a mapping, got {type(value).__name__}")
    return {str(k): v for k, v in value.items()}


def _step(fn, what: str, where: str):
    try:
        return fn()
    except InvalidConfigurationError as exc:
        raise ScreenError(f"{where}: {what}: {exc}") from exc


# ------------------------------------------------------------------ trial generation
def _grid_points(axes: Mapping[str, List[Any]]) -> List[Dict[str, Any]]:
    names = list(axes)
    if not names:
        return [{}]
    return [dict(zip(names, pt)) for pt in itertools.product(*(axes[n] for n in names))]


def _draw(rng: np.random.Generator, low: float, high: float, log: bool, n: int) -> np.ndarray:
    if log:
        return np.exp(rng.uniform(math.log(low), math.log(high), size=n))
    return rng.uniform(low, high, size=n)


def _lhs(rng: np.random.Generator, low: float, high: float, log: bool, n: int) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, n + 1)
    u = edges[:-1] + rng.uniform(0.0, 1.0, size=n) * (edges[1:] - edges[:-1])
    rng.shuffle(u)
    lo, hi = (math.log(low), math.log(high)) if log else (low, high)
    v = lo + u * (hi - lo)
    return np.exp(v) if log else v


def _sample_points(sample: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    if not sample:
        return []
    n = int(sample["n"])
    method = sample.get("method", "random")
    rng = np.random.default_rng(int(sample.get("seed", 0)))
    space = sample["space"]
    names = list(space)
    draw = _lhs if method == "lhs" else _draw
    cols = {name: draw(rng, float(s["low"]), float(s["high"]), bool(s.get("log", False)), n)
           for name, s in space.items()}
    return [{name: float(cols[name][i]) for name in names} for i in range(n)]


def _snap(name: str, value: Any, specs: Mapping[str, Any]) -> Any:
    """Round a sampled float to an int when the Config field is integer-typed."""
    spec = specs.get(name)
    if spec is not None and spec.type == "int" and isinstance(value, float):
        return int(round(value))
    return value


@dataclass(frozen=True)
class Trial:
    index: int
    source: str                 # "grid" or "sample"
    params: Dict[str, Any]      # the grid point or sample point values
    data_end: Optional[str]
    seed: int
    config: Config = field(compare=False, repr=False)

    @property
    def key(self) -> str:
        return config_hash(self.config)


def build_trials(spec: ScreenSpec) -> List[Trial]:
    """Every ``(grid point or sample point) x slice x seed``, in spec order; validates the whole
    spec (raises :class:`ScreenError` naming the offending key), including, for every trial, its
    effective ``DATA_END`` against the protected dev/test span (D-020, :func:`_preflight_data_end`).
    That preflight check reads each distinct data file's raw bars once (to resolve the implicit
    "use the newest data" case and the true protected-span boundary) but builds no windows and
    trains nothing."""
    base = spec.base()
    field_specs = Config.field_specs()
    points: List[Tuple[str, Dict[str, Any]]] = [("grid", p) for p in _grid_points(spec.axes)]
    points += [("sample", p) for p in _sample_points(spec.sample)]
    if not points:
        points = [("grid", {})]
    trials: List[Trial] = []
    idx = 0
    for source, point in points:
        overrides = {k: _snap(k, v, field_specs) for k, v in point.items()}
        for data_end in spec.slices:
            for seed in spec.seeds:
                point_overrides = dict(overrides)
                point_overrides["SEED"] = int(seed)
                if data_end is not None:
                    point_overrides["DATA_END"] = data_end
                cfg = _step(lambda p=point_overrides: base.copy(**p),
                           f"trial {idx} ({source} {point}, slice {data_end!r}, seed {seed})", spec.where())
                trials.append(Trial(idx, source, dict(point), data_end, int(seed), cfg))
                idx += 1
    _preflight_data_end(trials, spec)
    _check_min_epochs_per_trial(trials, spec)
    return trials


def _check_min_epochs_per_trial(trials: Sequence["Trial"], spec: ScreenSpec) -> None:
    """The min_epochs guard (NT-092 acceptance 5), re-checked per trial: ``EPOCHS`` is in
    ``_STRUCTURAL_IGNORE`` (a grid/sample axis MAY override it per trial), so an EXPLICIT
    ``rules.clip_skip_epochs`` that is fine against the spec-wide base ``EPOCHS``
    (:meth:`ScreenSpec.base`'s own guard) can still leave a SPECIFIC trial with fewer epochs than the
    skip - QA repair round 1, P2: an EPOCHS=1 trial under a 2-epoch base must not silently score zero
    steps. Only an explicit ``rules.clip_skip_epochs`` is refused; the default skip is counted in updates
    (NT-444, :meth:`ScreenSpec.clip_skip`), and a trial with no update after it is not judged on the clip rule
    (its row says so) rather than refused, because a trial's number of updates is known only once its data
    are prepared."""
    if "clip_skip_epochs" not in spec.rules:
        return
    for trial in trials:
        epochs = int(trial.config.EPOCHS)
        if spec.clip_skip_epochs >= epochs:
            raise ScreenError(f"{spec.where()}: trial {trial.index} (EPOCHS={epochs}): "
                              f"rules.clip_skip_epochs={spec.clip_skip_epochs} must be less than this "
                              "trial's EPOCHS (min_epochs guard: otherwise no epoch is ever scored)")


def _preflight_data_end(trials: Sequence["Trial"], spec: ScreenSpec) -> None:
    """D-020: validate every trial's ``DATA_END`` - explicit, or the implicit "use the newest data"
    case (``DATA_END`` unset, which ``apply_data_end`` leaves alone, since that is the ordinary, correct
    behaviour everywhere else, but which a screen never wants: its trials train on their whole slice) -
    against the protected dev/test span BEFORE any trial trains. A spec with any violating slice fails
    immediately here, with no training for ANY trial, not even the ones that would have been fine. Reads
    each distinct data file's raw, preprocessed bars once (cheap: no windows built), cached by
    (CSV_PATH, DATA_LOADER, PREPROCESSORS, RESAMPLE_MINUTES) across trials that share a file.

    The rule itself lives in :func:`neural_trade.data.processor.apply_data_end` (NT-091): on a file spanning at least
    64 days ``DATA_END_PROTECTED_DAYS`` cannot be lowered, and on a shorter file (the bundled 30-day CSV, which
    ``configs/screens/example_6h.yaml`` screens with 2 days) the protected part is at least the default layout's
    test block. This preflight only applies it to every trial up front."""
    from neural_trade.data.processor import DataProcessor, apply_data_end

    file_cache: Dict[Tuple[str, str, Tuple[str, ...], int], Any] = {}
    for trial in trials:
        cfg = trial.config
        fkey = (str(cfg.CSV_PATH), str(cfg.DATA_LOADER), tuple(cfg.PREPROCESSORS), int(cfg.RESAMPLE_MINUTES))
        df = file_cache.get(fkey)
        if df is None:
            dp = DataProcessor(cfg)
            df = file_cache[fkey] = dp.preprocess(dp.load_raw())
        probe_cfg = cfg if cfg.DATA_END is not None else cfg.copy(DATA_END=str(df["timestamp"].max()))
        try:
            apply_data_end(df, probe_cfg)
        except ValueError as exc:
            raise ScreenError(f"{spec.where()}: trial {trial.index} (slice {trial.data_end!r}): {exc}") from exc


def shard_of(index: int, shard: Optional[Tuple[int, int]]) -> bool:
    """True when trial ``index`` belongs to ``shard`` (``(i, N)``): ``index % N == i``. ``None``
    (no ``--shard``): every trial belongs to the single implicit shard."""
    if shard is None:
        return True
    i, n = shard
    return index % n == i


def parse_shard(text: Optional[str]) -> Optional[Tuple[int, int]]:
    if text is None:
        return None
    i_s, sep, n_s = text.partition("/")
    if not sep:
        raise ScreenError(f"--shard must be i/N, got {text!r}")
    try:
        i, n = int(i_s), int(n_s)
    except ValueError as exc:
        raise ScreenError(f"--shard must be i/N with integers, got {text!r}") from exc
    if n <= 0 or not (0 <= i < n):
        raise ScreenError(f"--shard must be i/N with 0 <= i < N, got {text!r}")
    return i, n


# ------------------------------------------------------------------ the light training path
def _as_float(value: Any) -> float:
    """A TensorFlow scalar (or a plain number) as a Python float."""
    return float(value.numpy()) if hasattr(value, "numpy") else float(value)


class _GradNormSampler(tf.keras.callbacks.Callback):
    """What the clip rule needs from a trial's training loop that the epoch logs alone cannot give (NT-444), and the
    joint gradient norm's telemetry.

    * **The updates.** Every training update is counted, per epoch (``epoch_updates``, ``epoch_first_update``: the
      global index of each epoch's first update), whether it was logged or not and whether its gradients were finite
      or not. With the history's per-epoch ``nonfinite_grad_steps`` they give the clip rule's denominator
      (:func:`_clip_health`): the finite judged updates, the judged updates minus the judged non-finite ones (a
      non-finite update has no norm to compare with the clip; its guarded gradients are zero and the model never
      counts it clipped).
    * **The skip.** The clip rule judges the updates after the first ``clip_skip_updates`` (global index >= the skip),
      or, with ``clip_skip_epochs``, every update of the epochs from that one on. Give one of the two; neither judges
      every update. The skipped opening updates carry the pre-training gradient (NT-092: the initial norm is far above
      the clip for a few updates before training has done anything), which is not the signal the rule is for.
    * **The partial epoch.** The model's per-group clip counters (``CustomTrainModel._grad_health``'s
      ``grad_clip_steps_main`` / ``grad_clip_steps_indicator``, NT-037) reach the history once per epoch. When the
      first judged update falls inside an epoch, the sampler reads both counters once, at that update's
      ``on_train_batch_begin`` (``counters_at_first_judged``): ``_EpochTrainLogs`` zeroes them at each epoch's begin
      and after its last batch, so they then hold exactly the epoch's skipped updates, and the epoch's judged count is
      its logged total minus this snapshot. The model's non-finite counter (``nonfinite_grad_steps``, a Keras ``Sum``
      that Keras zeroes at each epoch's begin) is read at the same moment (``"nonfinite"``), for the same subtraction.
      When the epoch length is unknown (``params['steps']`` is ``None``),
      ``_EpochTrainLogs`` zeroes them after every batch, the epoch totals hold only each epoch's last update, and
      ``counter_problem`` says so (the rule is then not judged).
    * **The joint norm** (telemetry; not judged since NT-444). ``grad_global_norm`` is the pre-clip norm of both
      groups together (``train_step`` computes it before the split), read from the exact epoch-Mean accumulator
      ``CustomTrainModel`` keeps (``_step_means['grad_global_norm']``, updated on logged steps only, per
      ``Config.TRAIN_METRICS_EVERY``): the delta between two observations is the value of the one logged update
      between them. Over the judged, logged updates with a finite joint norm (``n_valid_steps``; a non-finite one
      leaves this denominator) it keeps the max, the mean and the share above ``clip_norm``. "Above" is ``>``, as the
      counters and the clip itself: at equality ``tf.clip_by_global_norm`` leaves the gradients as they are. Before
      NT-444 this share, with ``>=``, was the clip rule's value; nothing clips the joint norm, and it can be above the
      clip while neither group is."""

    def __init__(self, clip_norm: float, *, clip_skip_epochs: Optional[int] = None,
                 clip_skip_updates: Optional[int] = None):
        super().__init__()
        if clip_skip_epochs is not None and clip_skip_updates is not None:
            raise ValueError("_GradNormSampler: clip_skip_epochs and clip_skip_updates are two units of one skip; "
                             "give one of them")
        self.clip_norm = float(clip_norm or 0.0)
        self.skip_unit = "epochs" if clip_skip_epochs is not None else "updates"
        self.skip_n = int((clip_skip_epochs if clip_skip_epochs is not None else clip_skip_updates) or 0)
        self.clip_skip_epochs = int(clip_skip_epochs or 0)   # the old attribute (NT-092), kept for readers
        self._epoch = -1
        self._prev_total = 0.0
        self._prev_count = 0.0
        # the updates (every training step)
        self.n_updates = 0
        self.epoch_updates: List[int] = []
        self.epoch_first_update: List[int] = []
        self.counters_at_first_judged: Optional[Dict[str, Any]] = None
        self.counter_problem: Optional[str] = None
        # the joint norm's telemetry (logged steps)
        self.n_steps = 0         # logged updates seen, judged or not
        self.n_valid_steps = 0   # judged logged updates with a finite joint norm (the denominator below)
        self.max_norm: Optional[float] = None
        self._sum_norm = 0.0
        self.n_joint_above_clip = 0

    # ------------------------------------------------------------ views
    @property
    def mean_norm(self) -> Optional[float]:
        return self._sum_norm / self.n_valid_steps if self.n_valid_steps else None

    @property
    def joint_above_clip_share(self) -> Optional[float]:
        """The share of the judged, logged updates with a finite joint norm whose joint norm was above ``clip_norm``,
        or ``None`` (JSON ``null``) when there was none: no valid step is no signal, and ``0.0`` would misread as
        "nothing was above the clip"."""
        return self.n_joint_above_clip / self.n_valid_steps if self.n_valid_steps else None

    def is_judged(self, update_index: int, epoch: int) -> bool:
        """Whether the clip rule judges the update with this global index (0-based) in this epoch."""
        if self.skip_unit == "epochs":
            return epoch >= self.skip_n
        return update_index >= self.skip_n

    @property
    def first_judged_update(self) -> Optional[int]:
        """The global index of the first judged update the trial ran, or ``None`` when it ran none."""
        if self.skip_unit == "epochs":
            for epoch, first in enumerate(self.epoch_first_update):
                if epoch >= self.skip_n and self.epoch_updates[epoch] > 0:
                    return first
            return None
        return self.skip_n if self.n_updates > self.skip_n else None

    # ------------------------------------------------------------ hooks
    def _open_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        self.epoch_first_update.append(self.n_updates)
        self.epoch_updates.append(0)

    def on_epoch_begin(self, epoch, logs=None):
        self._open_epoch(int(epoch))
        self._prev_total = 0.0
        self._prev_count = 0.0
        params = getattr(self, "params", None) or {}
        if "steps" in params and params.get("steps") is None and self.counter_problem is None:
            self.counter_problem = ("the epoch length was unknown (params['steps'] is None), so _EpochTrainLogs reset "
                                    "the clip counters after every batch and the epoch totals hold only the last update")

    def on_train_batch_begin(self, batch, logs=None):
        # one read per trial: the counters at the first judged update, when it falls inside an epoch
        if (self.skip_unit != "updates" or batch == 0 or self.n_updates != self.skip_n
                or self.counters_at_first_judged is not None):
            return
        snap: Dict[str, Any] = {"epoch": self._epoch, "batch": int(batch), "update": self.n_updates}
        health = getattr(self.model, "_grad_health", None)
        try:
            for group in CLIP_GROUPS:
                key = f"grad_clip_steps_{group}"
                if health is not None and key in health:
                    snap[group] = _as_float(health[key].result())
            nonfinite = getattr(self.model, "nonfinite_grad_steps", None)
            if nonfinite is not None:
                snap["nonfinite"] = _as_float(nonfinite.result())
        except Exception as exc:  # never break training; the rule is then not judged
            self.counter_problem = f"the clip counters could not be read at the first judged update: {exc}"
        self.counters_at_first_judged = snap

    def on_train_batch_end(self, batch, logs=None):
        if not self.epoch_updates:   # a caller that never opened an epoch (a test): epoch 0
            self._open_epoch(0)
        index = self.n_updates
        self.n_updates += 1
        self.epoch_updates[-1] += 1
        judged = self.is_judged(index, self._epoch)
        m = getattr(self.model, "_step_means", {}).get("grad_global_norm")
        if m is None:
            return
        try:
            total, count = float(m.total.numpy()), float(m.count.numpy())
        except Exception:  # telemetry only: never break training
            return
        if count > self._prev_count:
            value = (total - self._prev_total) / (count - self._prev_count)
            self._prev_total, self._prev_count = total, count
            self.n_steps += 1
            if not judged:   # the opening updates the clip rule skips (see the class docstring)
                return
            if not math.isfinite(value):  # no valid signal from this step: it leaves this telemetry's denominator
                return
            self.n_valid_steps += 1
            self._sum_norm += value
            self.max_norm = value if self.max_norm is None else max(self.max_norm, value)
            if self.clip_norm > 0 and value > self.clip_norm:
                self.n_joint_above_clip += 1


def _clip_health(hist: Mapping[str, Sequence[Any]], sampler: _GradNormSampler) -> Dict[str, Any]:
    """The clip rule's numbers of one trial (NT-444): each group's share of the finite judged updates whose pre-clip
    norm was above ``GRAD_CLIP_NORM`` (the model's own per-epoch counters ``grad_clip_steps_<group>``, every update
    counted), the larger of the two (what ``max_clipped_share`` judges; a lower bound of the share on which either
    group was scaled down, which per-epoch counters cannot give), the judged updates and how many of them were
    non-finite (``clip_judged_updates``, ``clip_judged_nonfinite_updates``), and ``clip_rule``, which states all this
    and, when nothing could be judged, why (``not_judged``).

    The denominator is the finite judged updates (:data:`CLIP_SHARE_DENOMINATOR`; the lead's ruling of 2026-12-23): the
    judged updates minus the judged non-finite ones, from the history's per-epoch ``nonfinite_grad_steps``. A
    non-finite update has no norm to compare with the clip (the guard zeroes its gradients, so the model never counts
    it clipped), and ``max_nonfinite_grad_steps`` judges it; counted as "not clipped" it would let the worst trial pass
    this rule (a learning rate x100: 11 of 11 finite judged updates clipped, read as 11 of 30).

    A judged epoch counts whole; the epoch the first judged update falls in counts its logged totals minus the
    counters the sampler read at that update (:class:`_GradNormSampler`), the non-finite counter included. A group
    whose counter is not in the history is left out (a model with one group). The rule is not judged with neither
    group; without ``nonfinite_grad_steps``; with a counter that is non-finite, missing for an epoch, negative, or
    larger than the epoch's judged updates (a clip counter: than its finite judged updates); or with no finite judged
    update (the non-finite rule fails such a trial)."""
    unit, skip = sampler.skip_unit, sampler.skip_n
    rule: Dict[str, Any] = {"judges": "clipped_share_larger_group", "statement": CLIP_SHARE_BOUND,
                            "denominator": CLIP_SHARE_DENOMINATOR,
                            "counters": [f"grad_clip_steps_{g}" for g in CLIP_GROUPS],
                            "compare": "pre-clip group norm > GRAD_CLIP_NORM", "clip_norm": sampler.clip_norm,
                            "skip": {"unit": unit, "n": skip}, "updates": sampler.n_updates,
                            "first_judged_update": sampler.first_judged_update, "not_judged": None}
    out: Dict[str, Any] = {"clipped_share_main": None, "clipped_share_indicator": None,
                           "clipped_share_larger_group": None, "clip_judged_updates": 0,
                           "clip_judged_nonfinite_updates": 0, "clip_rule": rule}

    def not_judged(reason: str) -> Dict[str, Any]:
        rule["not_judged"] = reason
        return out

    groups = [g for g in CLIP_GROUPS if f"grad_clip_steps_{g}" in hist]
    if sampler.counter_problem:
        return not_judged(sampler.counter_problem)
    if not groups:
        return not_judged("the training history has no grad_clip_steps_main or grad_clip_steps_indicator")
    if "nonfinite_grad_steps" not in hist:
        return not_judged("the training history has no nonfinite_grad_steps, so the finite judged updates (the "
                          "denominator) are not known")
    snap = sampler.counters_at_first_judged

    def judged_count(key: str, snap_key: str, epoch: int, skipped_here: int) -> Tuple[Optional[float], Optional[str]]:
        """An epoch's count in the history's ``key`` over its judged updates, or why it cannot be read."""
        series = list(hist.get(key) or [])
        if epoch >= len(series):
            return None, f"the training history has no {key} for epoch {epoch}"
        try:
            count = float(series[epoch])
        except (TypeError, ValueError):
            count = float("nan")
        if not math.isfinite(count):
            return None, f"{key} of epoch {epoch} is not finite"
        if skipped_here:   # the epoch the first judged update falls in: minus the counter read at it
            if not snap or snap.get("epoch") != epoch or snap.get("batch") != skipped_here or snap_key not in snap:
                return None, (f"the counters at the first judged update (epoch {epoch}, batch {skipped_here}) were "
                              f"not read ({key})")
            count -= float(snap[snap_key])
        return count, None

    judged_total, nonfinite_total = 0, 0.0
    clipped = {g: 0.0 for g in groups}
    for epoch, (first, n_updates) in enumerate(zip(sampler.epoch_first_update, sampler.epoch_updates)):
        if unit == "epochs":
            skipped_here = n_updates if epoch < skip else 0
        else:
            skipped_here = min(n_updates, max(0, skip - first))
        judged_here = n_updates - skipped_here
        if judged_here <= 0:
            continue
        nonfinite, why = judged_count("nonfinite_grad_steps", "nonfinite", epoch, skipped_here)
        if why:
            return not_judged(why)
        if nonfinite < 0 or nonfinite > judged_here:
            return not_judged(f"nonfinite_grad_steps counts {nonfinite:g} non-finite updates of the {judged_here} "
                              f"judged in epoch {epoch}: inconsistent")
        finite_here = judged_here - nonfinite
        for g in groups:
            count, why = judged_count(f"grad_clip_steps_{g}", g, epoch, skipped_here)
            if why:
                return not_judged(why)
            if count < 0 or count > finite_here:
                return not_judged(f"grad_clip_steps_{g} counts {count:g} clipped updates of the {finite_here:g} "
                                  f"finite judged in epoch {epoch}: inconsistent")
            clipped[g] += count
        judged_total += judged_here
        nonfinite_total += nonfinite
    if judged_total == 0:
        what = (f"the first {skip} epochs (the trial ran {len(sampler.epoch_updates)})" if unit == "epochs"
                else f"the first {skip} updates (the trial ran {sampler.n_updates})")
        return not_judged(f"no update after {what}")
    out["clip_judged_updates"] = judged_total
    out["clip_judged_nonfinite_updates"] = int(round(nonfinite_total))
    finite_total = judged_total - nonfinite_total
    if finite_total <= 0:
        return not_judged(f"none of the {judged_total} judged updates was finite (max_nonfinite_grad_steps judges "
                          "them)")
    for g in groups:
        out[f"clipped_share_{g}"] = clipped[g] / finite_total
    out["clipped_share_larger_group"] = max(out[f"clipped_share_{g}"] for g in groups)
    return out


def clip_fields(health: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """A row's clip numbers under the names since NT-444, for a stored row of either kind (the screen's name mapping).

    A row since NT-444 carries ``health.clip_rule``: its values are read as they are, and the judged share is
    ``clipped_share_larger_group`` (``basis: "groups"``); ``clip_judged_nonfinite_updates`` is ``None`` in a row written
    before the lead's ruling of 2026-12-23 (its shares were of every judged update). A row before NT-444 carries the
    joint norm's telemetry under
    the old names (:data:`JOINT_NORM_RENAMES`): ``clipped_share`` -> ``joint_grad_norm_above_clip_share``,
    ``grad_global_norm_max`` -> ``joint_grad_norm_max``, ``grad_global_norm_mean`` -> ``joint_grad_norm_mean``; its
    judged share is its old ``clipped_share`` (``basis: "joint"``: the joint norm at or above the clip, as its rule
    judged it), and its group shares are ``None`` (not recorded). ``judged_share`` and ``basis`` are what
    :func:`apply_rules` judges, so a stored row is judged as it was."""
    h = health or {}
    if "clip_rule" in h:
        out = {k: h.get(k) for k in ("clipped_share_main", "clipped_share_indicator", "clipped_share_larger_group",
                                     "clip_judged_updates", "clip_judged_nonfinite_updates",
                                     "joint_grad_norm_above_clip_share", "joint_grad_norm_max",
                                     "joint_grad_norm_mean", "joint_grad_norm_steps")}
        rule = h.get("clip_rule") or {}
        out.update(judged_share=h.get("clipped_share_larger_group"), basis="groups",
                   not_judged=rule.get("not_judged") if isinstance(rule, Mapping) else None)
        return out
    out = {"clipped_share_main": None, "clipped_share_indicator": None, "clipped_share_larger_group": None,
           "clip_judged_updates": None, "clip_judged_nonfinite_updates": None, "joint_grad_norm_steps": None}
    out.update({new: h.get(old) for old, new in JOINT_NORM_RENAMES.items()})
    out.update(judged_share=h.get("clipped_share"), basis="joint", not_judged=None)
    return out


def _last_finite(series: Optional[Sequence[Any]]) -> Optional[float]:
    for v in reversed(list(series or [])):
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            return v
    return None


def _term_multiplier(key: str, cfg: Config, model: Any = None) -> float:
    """The extra factor needed to turn the value ``CustomTrainModel`` logs for ``key``
    (``training/custom_model.py``'s ``_update_diagnostics`` scalars, read from ``history.history``)
    into its true contribution to the total loss (``losses/functions.py:custom_loss``'s ``total``),
    so that ``loss_term_shares`` (below) reflects what a trial's LAMBDA_* values actually did, not
    their raw, un-weighted magnitude.

    Traced against ``custom_loss`` line by line (round 2 re-check, NT-088 QA finding 5): the
    per-term LAMBDA_* is applied INSIDE ``custom_loss`` before the value is returned in
    ``LossComponents`` for most of the physics/regularisation terms, so most of them are already
    fully weighted when logged. Only direction, NLL, CRPS and soft-ECE are logged as the RAW,
    un-weighted per-example loss (``LossComponents`` carries ``dir_loss_h*``/``nll_h*_val``/
    ``crps_h*_val``/``soft_ece_h*_val`` straight from their computation, never ``total_dir_loss``
    etc.). Four groups:

    - already fully weighted per horizon inside ``custom_loss`` before being logged, multiplier
      1.0: ``point_loss`` (LAMBDA_SHORT/POINT/LONG applied per horizon), ``t_perp_loss``
      (``c.t_perp_total`` IS ``lambda_t_perp * (...)``, not the raw per-horizon sum -- round 1's
      table put this term in the RAW group by mistake, which double-counted LAMBDA_T_PERP: a
      LAMBDA_T_PERP of 100 reported a share of ~78 instead of the true ~0.78), ``casimir_loss``
      (``casimir_val = lambda_casimir * casimir_interference_loss(...)``), ``hd_loss``
      (``hd_val = lambda_hd * hyper_decoherence_coupling_loss(...)``), ``ife_loss``
      (``ife_val = lambda_ife * information_flow_entropy_loss(...)``), ``vac_overflow_loss``
      (``vac_overflow_val = lambda_vac_overflow * vacuum_overflow_t_perp_loss(...)``), ``vac_loss``
      (LAMBDA_VAC is a threshold inside ``vacuum_bandwidth_loss``'s relu clamp, not a multiplicative
      weight, and ``total`` adds ``vac_val`` with an implicit weight of 1);
    - logged already-weighted but missing ONE further OUTER multiplier ``total`` applies on top:
      ``trend_loss`` needs LAMBDA_TREND_OUTER; ``inter_reg`` (pre-weighted by LAMBDA_INTER, a
      Config-only field never touched by calibration or ablation) and ``vol_loss`` (pre-weighted by
      ``model.lambda_vol``, which calibration/ablation DO update, so it is already correct at the
      point it is logged) each need the further fixed 0.1 outer weight ``custom_loss`` gives them;
    - logged RAW / un-weighted: ``dir_loss``, ``nll_loss``, ``crps_loss``, ``soft_ece_loss``.
      ``total`` only ever sees them multiplied by their LAMBDA_* (and, for direction and NLL, an
      outer multiplier too). ``reg_loss`` is logged but ``total`` uses ``0 * reg_loss`` (never
      affects it): multiplier 0.0.

    When ``model`` (the trained ``CustomTrainModel``) is given, the multiplier for the four raw
    terms and ``trend_loss`` is read from the model's OWN lambda attributes -- ``model.lambda_dir``,
    ``model.lambda_var``, ``model.lambda_crps``, ``model.lambda_soft_ece`` and (since NT-092)
    ``model.lambda_dir_outer``/``lambda_nll_outer``/``lambda_trend_outer`` -- all live ``tf.Variable``
    properties (``training/lambdas.py``) -- rather than the pre-run ``cfg.LAMBDA_*``. This matters whenever ``run.calibrate`` (default True) rescaled them
    after training, or ``ABLATE_LAMBDAS`` zeroed one: reading ``cfg`` alone made shares sum to
    1.232 in a calibrated repro instead of ~1 (QA finding 5). ``model=None`` (e.g. a bare
    ``history``/``cfg`` reconstruction in a test) falls back to ``cfg.LAMBDA_*``, unchanged from
    round 1.

    This is an approximation of ``total`` itself: two further terms ``custom_loss`` can add
    (``dir_align_loss`` via LAMBDA_DIR_ALIGN_OUTER, ``coherence_penalty`` via
    LAMBDA_COHERENCE_OUTER) are not logged as separate history keys at all, so they are not in
    ``loss_term_shares``; both default to an outer weight of 0 (LAMBDA_DIR_ALIGN_OUTER) or a small
    one, so shares sum close to but not always exactly 1.0."""
    def _live(attr: str, cfg_name: str, default: float = 1.0) -> float:
        if model is not None:
            return float(getattr(model, attr, getattr(cfg, cfg_name, default)))
        return float(getattr(cfg, cfg_name, default))

    if key == "trend_loss":
        return _live("lambda_trend_outer", "LAMBDA_TREND_OUTER")
    if key == "dir_loss":
        return _live("lambda_dir_outer", "LAMBDA_DIR_OUTER") * _live("lambda_dir", "LAMBDA_DIR")
    if key == "nll_loss":
        return _live("lambda_nll_outer", "LAMBDA_NLL_OUTER") * _live("lambda_var", "LAMBDA_VAR")
    if key == "crps_loss":
        return _live("lambda_crps", "LAMBDA_CRPS")
    if key == "soft_ece_loss":
        return _live("lambda_soft_ece", "LAMBDA_SOFT_ECE")
    if key == "unsigned_loss":   # NT-320: logged raw, enters the total times LAMBDA_UNSIGNED
        return _live("lambda_unsigned", "LAMBDA_UNSIGNED")
    if key == "reg_loss":
        return 0.0
    if key in ("inter_reg", "vol_loss"):
        return 0.1
    # already fully weighted inside custom_loss before being logged: point_loss, t_perp_loss,
    # casimir_loss, vac_loss, hd_loss, ife_loss, vac_overflow_loss.
    return 1.0


def _note_calib_failure(health: Dict[str, Any], calib_result: Optional[Dict[str, Any]]) -> None:
    """Fold ``calibrate_loss_weights``'s NT-111 failure record (``calib_failed``/``calib_mode``/
    ``calib_error``, never raised) into a trial's ``health`` dict in place, so :func:`run_trial` can
    fail the trial the same way :func:`neural_trade.experiments.scorer.score_result` does for an
    ordinary training run (NT-112: both ``_run_trial_light`` and ``_TrialGroup.run_one`` call
    ``calibrate_loss_weights`` and, before this, discarded its return value -- a screen trial whose
    calibration failed trained and scored with restored, uncalibrated lambdas and no record at all,
    even in gradient mode or with ``CALIB_FAIL_LOUD``). A successful or skipped calibration
    (``calib_result`` ``None`` or without ``calib_failed``) leaves ``health`` untouched."""
    if calib_result and calib_result.get("calib_failed"):
        health["calib_failed"] = True
        health["calib_mode"] = calib_result.get("calib_mode")
        health["calib_error"] = calib_result.get("calib_error")


def _masked_steps(hist: Mapping[str, Sequence[Any]]) -> Tuple[Dict[str, int], Dict[str, int]]:
    """``(train, val)``: per non-finite guard site, the training steps (``masked_<site>``) and validation batches
    (``val_masked_<site>``) on which its mask fired, summed over the epochs; sites that never fired are left out (NT-390).
    The counters run on every step, whatever ``TRAIN_METRICS_EVERY`` is (``CustomTrainModel._mask_counters``), so this
    reads the same at every cadence. A non-finite count (it should not happen) is counted as one step."""
    train: Dict[str, int] = {}
    val: Dict[str, int] = {}
    for key, series in hist.items():
        if key.startswith("val_masked_"):
            out, site = val, key[len("val_masked_"):]
        elif key.startswith("masked_"):
            out, site = train, key[len("masked_"):]
        else:
            continue
        n = 0
        for v in series:
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            n += int(round(f)) if math.isfinite(f) else 1
        if n > 0:
            out[site] = n
    return train, val


def _health_from_history(history, sampler: _GradNormSampler, cfg: Config, model: Any = None) -> Dict[str, Any]:
    """The health numbers of one trial's ``history`` (``CustomTrainModel.fit``'s return). ``model``
    is the trained ``CustomTrainModel``, when available: passed through to :func:`_term_multiplier`
    so ``loss_term_shares`` reflects the lambdas actually applied during training -- post-calibration
    (``run.calibrate``) and post-``ABLATE_LAMBDAS`` -- rather than the pre-run ``cfg.LAMBDA_*``
    (NT-088 QA finding 5). ``model=None`` (tests that only have a fake ``history`` and a ``cfg``)
    falls back to ``cfg.LAMBDA_*``, unchanged from round 1."""
    hist: Dict[str, List[Any]] = dict(getattr(history, "history", None) or {})
    all_values = [v for series in hist.values() for v in series]
    finite = all(math.isfinite(float(v)) for v in all_values) if all_values else False
    loss_series = [float(v) for v in hist.get("loss", [])]
    nonfinite_total = sum(int(round(float(v))) for v in hist.get("nonfinite_grad_steps", [])
                          if math.isfinite(float(v)))
    train_loss_drop = None
    if len(loss_series) >= 1 and math.isfinite(loss_series[0]) and loss_series[0] != 0 \
            and math.isfinite(loss_series[-1]):
        train_loss_drop = (loss_series[0] - loss_series[-1]) / abs(loss_series[0])
    final_total = _last_finite(hist.get("loss"))
    term_shares = {}
    if final_total not in (None, 0.0):
        for key in LOSS_TERM_KEYS:
            v = _last_finite(hist.get(key))
            if v is not None:
                term_shares[key] = (v * _term_multiplier(key, cfg, model)) / final_total
    masked_steps, val_masked_steps = _masked_steps(hist)
    return {
        "finite": bool(finite),
        "nonfinite_grad_steps": nonfinite_total,
        "masked_steps": masked_steps,
        "val_masked_steps": val_masked_steps,
        **_clip_health(hist, sampler),   # NT-444: the clip rule's per-group shares and clip_rule
        # the joint norm of both groups (telemetry, not judged; JOINT_NORM_RENAMES has the names before NT-444)
        "joint_grad_norm_max": sampler.max_norm,
        "joint_grad_norm_mean": sampler.mean_norm,
        "joint_grad_norm_above_clip_share": sampler.joint_above_clip_share,
        "joint_grad_norm_steps": sampler.n_valid_steps,
        "n_logged_steps": sampler.n_steps,
        "train_loss_drop": train_loss_drop,
        "final_train_loss": final_total,
        "final_val_loss": _last_finite(hist.get("val_loss")),
        "loss_term_shares": term_shares,
        "max_term_share": max(term_shares.values()) if term_shares else None,
        "epochs_run": len(loss_series),
    }


_THRESHOLDS_CACHE: Dict[str, Any] = {}


def _monitor_thresholds(cfg: Config):
    """The monitor thresholds file ``cfg.MONITOR_THRESHOLDS`` names (NT-333; default v2), loaded once per process."""
    from neural_trade.training.monitor import load_thresholds, monitor_thresholds_of

    name = monitor_thresholds_of(cfg)
    if name not in _THRESHOLDS_CACHE:
        _THRESHOLDS_CACHE[name] = load_thresholds(name)
    return _THRESHOLDS_CACHE[name]


def _output_checks_skip_reason(cfg: Config) -> Optional[str]:
    """Why the output checks do not run for ``cfg``'s trial, or None when they run (NT-423). They are the monitor's
    detectors, so they follow the monitor's own off switches, as ``training.monitor.build_monitor`` does:
    ``MONITOR_MODE: off`` (nothing is loaded or built) and a thresholds file with ``enabled: false``. ``MONITOR_MODE:
    soft`` does not change them: it only says whether a hard alarm stops a training run, and a screen trial whose
    output detector fires fails whatever the detector's severity. A thresholds file that cannot be read is not a
    reason to skip (:func:`_output_checks` records the error, and the trial fails on it)."""
    from neural_trade.training.monitor import monitor_mode_of

    if monitor_mode_of(cfg) == "off":
        return "MONITOR_MODE is off: no monitor, so no output checks"
    try:
        th = _monitor_thresholds(cfg)
    except Exception:
        return None
    if not th.enabled:
        return f"the thresholds file {th.file} says enabled: false: no monitor, so no output checks"
    return None


def _output_checks(model, val_block: Mapping[str, Any], cfg: Config, probe=None) -> Dict[str, Any]:
    """NT-358: the trial's output statistics at its end and the monitor's verdict on them. One forward pass of the
    monitor's own probe (:func:`neural_trade.training.monitor.build_output_probe`; ``probe``, a ``(fn, gru_index)``
    pair already built for this model, is reused) over the first ``probe_samples`` validation windows and their scaled
    targets, the statistics of :func:`neural_trade.training.monitor.output_probe_stats`, then each of
    :data:`OUTPUT_DETECTORS` evaluated by the monitor's own detector function at the threshold of the run's thresholds
    file (and of its layout, NT-357). A detector the file disables, or that cannot be evaluated (no Bi-GRU, ...), is
    listed but never fires. ``fired`` names the detectors that fired; ``error`` is set when the check could not run.

    NT-423: under ``MONITOR_MODE: off`` or a thresholds file with ``enabled: false`` nothing runs (no forward pass);
    ``skipped`` holds the reason (:func:`_output_checks_skip_reason`) and :func:`apply_rules` writes it into the row's
    ``notes``. ``monitor_mode`` records the trial's mode; ``soft`` judges as ``on`` does."""
    from neural_trade.training.monitor import (EPOCH_DETECTORS, Skip, build_output_probe, match_layout,
                                               monitor_mode_of, output_probe_stats)

    t0 = time.perf_counter()
    out: Dict[str, Any] = {"thresholds": None, "thresholds_file": None, "layout": None, "n_windows": 0,
                           "stats": {}, "detectors": {}, "fired": []}
    try:
        out["monitor_mode"] = monitor_mode_of(cfg)
        skip = _output_checks_skip_reason(cfg)
        if skip is not None:
            if out["monitor_mode"] != "off":
                th = _monitor_thresholds(cfg)
                out.update(thresholds=th.version, thresholds_file=th.file)
            out["skipped"] = skip
            out["seconds"] = time.perf_counter() - t0
            return out
        th = _monitor_thresholds(cfg)
        out.update(thresholds=th.version, thresholds_file=th.file)
        layout = match_layout(th.layouts, cfg)
        out["layout"] = layout
        n = th.probe_samples
        x = np.asarray(val_block["X"], dtype="float32")[:n]
        y = np.asarray(val_block["y_scaled"])[:n] if val_block.get("y_scaled") is not None else None
        out["n_windows"] = int(len(x))
        if len(x) == 0:
            raise ValueError("no validation windows to probe")
        fn, gru_index = probe if probe is not None else build_output_probe(model)
        res = fn(tf.constant(x))
        res = [np.asarray(r) for r in (res if isinstance(res, (list, tuple)) else [res])]
        stats = output_probe_stats(res, gru_index, y, th)
        out["stats"] = stats
        row = dict(stats)
        for name in OUTPUT_DETECTORS:
            info = EPOCH_DETECTORS[name]
            s = th.spec(name, layout=layout)
            entry: Dict[str, Any] = {"value": None, "threshold": s.get("threshold"), "op": s.get("op", info.op),
                                     "severity": s.get("severity"), "fired": False, "detail": None}
            if not s or s.get("threshold") is None or s.get("enabled") is False:
                entry["detail"] = "disabled in the thresholds file"
            else:
                res_d = info.fn([row], s.get("params") or {}, {})
                if res_d is None or isinstance(res_d, Skip):
                    entry["detail"] = str(res_d) if res_d is not None else "not evaluated"
                else:
                    value, detail = res_d
                    entry["detail"] = detail
                    if value is not None and math.isfinite(float(value)):
                        entry["value"] = float(value)
                        thr = float(s["threshold"])
                        entry["fired"] = value > thr if entry["op"] == "gt" else value < thr
            out["detectors"][name] = entry
            if entry["fired"]:
                out["fired"].append(name)
    except Exception as exc:   # recorded on the row; apply_rules fails the trial on it
        logger.warning("screen output checks failed", exc_info=True)
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["seconds"] = time.perf_counter() - t0
    return out


def _direction_auc(model, val_block: Mapping[str, Any], cfg: Config, target_scaler) -> Dict[str, Any]:
    """Per-horizon direction AUC on the validation block (labelled with its noise level, D-012:
    ``n`` non-deadband rows and ``n_eff = n // horizon bars``, the block being one contiguous
    stretch)."""
    from neural_trade.core.postprocess import heads_to_predictions
    from neural_trade.metrics.statistics import auc_score
    from neural_trade.training.unsigned import split_model_outputs

    X = np.asarray(val_block["X"], dtype="float32")
    n = int(len(val_block["y_raw"]))
    ds = tf.data.Dataset.from_tensor_slices(X).batch(int(cfg.BATCH_SIZE))
    heads, _ = split_model_outputs(model, model.predict(ds, verbose=0))   # NT-320: the unsigned head's left out
    preds = heads_to_predictions(heads, n, float(target_scaler.scale_[0]), float(target_scaler.mean_[0]), cfg)
    y_raw = np.asarray(val_block["y_raw"], dtype=float)
    last_close = np.asarray(val_block["last_close"], dtype=float).reshape(-1)
    deadband = float(cfg.DIR_DEADBAND_BPS) / 10000.0
    horizons = list(cfg.HORIZON_STEPS)
    out: Dict[str, Any] = {}
    for i, h in enumerate(keys_for(cfg)):
        if i >= y_raw.shape[1]:
            continue
        ret = y_raw[:, i] / np.where(np.abs(last_close) > 1e-9, last_close, np.nan)
        mask = np.isfinite(ret) & (np.abs(ret) > deadband)
        n_masked = int(mask.sum())
        n_eff = max(1, n_masked // int(horizons[i])) if i < len(horizons) and n_masked else None
        row: Dict[str, Any] = {"auc": None, "n": n_masked, "n_eff": n_eff}
        y_true = (ret[mask] > 0).astype(int)
        if n_masked >= 2 and len(np.unique(y_true)) >= 2:
            prob = np.asarray(preds["direction_prob"][h], dtype=float)[mask]
            auc = auc_score(y_true, prob)
            row["auc"] = auc if math.isfinite(auc) else None
        out[h] = row
    return out


def _load_cached(cfg: Config, cache: Dict[str, Any]) -> Tuple[Any, Any]:
    """``(df, close)`` of ``cfg``'s prepared data (:meth:`DataProcessor.load_and_prepare_data`,
    already sliced to ``DATA_END``), computed once per :func:`data_key` and cached in ``cache``
    across trials that share it (tested directly: tests/test_screen.py). The whole file's preprocessed
    frame is loaded once per file (:func:`_frame_key`) and every ``DATA_END`` slice is cut from it
    (:meth:`DataProcessor.prepare_frame`, NT-091): a slice no longer reloads and re-preprocesses the file."""
    from neural_trade.data.processor import DataProcessor

    key = data_key(cfg)
    cached = cache.get(key)
    if cached is None:
        dp = DataProcessor(cfg)
        fkey = _frame_key(cfg)
        frame = cache.get(fkey)
        if frame is None:
            frame = cache[fkey] = dp.preprocess(dp.load_raw())
        cached = dp.prepare_frame(frame)
        cache[key] = cached
    return cached


def _frame_key(cfg: Config) -> str:
    """The cache key of the whole file's preprocessed frame: :func:`data_key` without ``DATA_END`` (every other field
    that can change the loaded or preprocessed bars stays in it, NT-091)."""
    return "frame:" + data_key(cfg.copy(DATA_END=None))


def _windowed_cached(cfg: Config, cache: Dict[str, Any]) -> Tuple[Any, Any, Any, Any, Any]:
    """``(X_seq, y_seq, last_close_seq, extended_trends, X_model)`` of ``cfg``'s sliding windows
    (:meth:`DataProcessor.build_windows`, trimmed to ``MAX_SEQUENCE_COUNT``), computed once per
    :func:`_window_key` and cached in ``cache`` across trials that share it. Windowing loops every bar
    (``data/windowing.py:make_sequences_with_extended_trends``) and used to re-run on every trial even
    though every field it reads is already part of ``data_key`` (LOOKBACK, HORIZON_STEPS,
    EXTENDED_TREND_PERIODS, WINDOW_STEP, MAX_SEQUENCE_COUNT): a 10-18 second cost per trial on the
    long file that this cache removes for every trial after the first sharing a key. Kept under
    :func:`_window_key` (``"win:"`` + :func:`data_key`, plus ``":ctx"`` when the variance-context channels
    are built, NT-331), so it never collides with :func:`_load_cached`'s ``(df, close)`` entry for the
    same data key and a trial without the context never reuses windows built with it (or the reverse).
    The raw context features go under ``"ctx:" + key`` and the fold plan under ``"plan:" + key``."""
    from neural_trade.data.processor import DataProcessor

    key = _window_key(cfg)
    cached = cache.get(key)
    if cached is None:
        df, close = _load_cached(cfg, cache)
        builder = DataProcessor(cfg)
        cached = builder.build_windows(close, df)
        cache[key] = cached
        cache["plan:" + key] = (builder._plan, builder._lo)       # the folds were cut with the holes in view (NT-041)
        # NT-331: the raw variance-context features of the same sequences (None when the context is off); the
        # processor's own function builds them, and prepare_datasets_from_windows appends and standardises them
        cache["ctx:" + key] = builder._context
        cache["anchors:" + key] = builder._anchors   # NT-320: the sequences' anchors, for the unsigned labels
    return cached


def _unsigned_cached(cfg: Config, cache: Dict[str, Any], wkey: str):
    """NT-320: the unsigned labels of the cached windows of ``wkey`` for ``cfg``'s events (``[N, H, E]``), computed
    once per window key and event list from the bar frame at the windows' own anchors; None without the head (the
    window key does not hold UNSIGNED_TARGETS, so trials with and without the head share windows, not labels)."""
    from neural_trade.core.unsigned import events_of
    from neural_trade.data.unsigned_targets import labels_for_anchors

    events = events_of(cfg)
    if not events:
        return None
    key = f"uns:{wkey}:{','.join(events)}"
    if key not in cache:
        df, _close = _load_cached(cfg, cache)
        cache[key] = labels_for_anchors(cfg, df, cache["anchors:" + wkey])
    return cache[key]


def _window_key(cfg: Config) -> str:
    """The window cache's key: :func:`data_key` plus whether the variance-context channels are built (NT-331;
    VARIANCE_CONTEXT is not a data-group field, so ``data_key`` alone would reuse a cache built the other way)."""
    return "win:" + data_key(cfg) + (":ctx" if context_size(cfg) else "")


class _EpochTimer(tf.keras.callbacks.Callback):
    """Wall-clock seconds per epoch, for the phase-2 tracing decision (RUNBOOK "Screen mode"):
    ``trace_time ~= epoch_s[0] - median(epoch_s[1:])`` estimates the one-off tf.function tracing cost
    folded into the first epoch's wall time."""

    def __init__(self):
        super().__init__()
        self.epoch_s: List[float] = []
        self._t0: Optional[float] = None

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_s.append(time.perf_counter() - (self._t0 if self._t0 is not None else time.perf_counter()))


@dataclass
class _PreparedTrial:
    """One trial's data, ready for ``fit``: everything :func:`_run_trial_light` and
    :meth:`_TrialGroup.run_one` both need, built by the shared :func:`_prepare_trial_data` (NT-092:
    factored out so the reuse path does not duplicate the fresh path's data handling)."""
    train_ds: Any
    val_ds: Any
    val_block: Mapping[str, Any]
    target_scaler: Any
    y_train: Any
    n_train: int
    load_s: float
    prep_s: float
    X_train: Any = None     # the training windows (TRUNK_INPUT_NORM's statistics, NT-305)
    last_close_train: Any = None   # the training windows' last closes (DIRECTION_SKIP_INIT's labels, NT-307)
    unsigned_train: Any = None     # the training windows' unsigned labels (the head's start, NT-320; None: no head)


def _fit_trunk_norm(cfg: Config, base_model, prepared: _PreparedTrial) -> None:
    """TRUNK_INPUT_NORM (NT-305): measure the trunk-input statistics on this trial's training windows
    at the current (initial) weights, as training/trainer.py does. No-op when the switch is off."""
    if str(getattr(cfg, "TRUNK_INPUT_NORM", "none")).lower() == "none":
        return
    from neural_trade.models.layers.trunk_input_norm import fit_trunk_input_norm

    fit_trunk_input_norm(base_model, prepared.X_train)


def _fit_direction_skip(cfg: Config, base_model, prepared: _PreparedTrial) -> None:
    """DIRECTION_SKIP_STANDARDIZE / DIRECTION_SKIP_INIT='logistic' (NT-307): the skip statistics and the
    logistic start from this trial's training windows and labels, as training/trainer.py does. No-op when
    both switches are at their defaults."""
    from neural_trade.models.layers.direction_skip import fit_direction_skip, needs_fit

    if not needs_fit(cfg):
        return
    fit_direction_skip(base_model, cfg, prepared.X_train, prepared.y_train, prepared.last_close_train)


def _fit_unsigned_head(cfg: Config, base_model, prepared: _PreparedTrial) -> None:
    """The unsigned head's skip set to the HAR logistic of this trial's training windows (NT-320), as
    training/trainer.py does. No-op without ``UNSIGNED_TARGETS``."""
    if prepared.unsigned_train is None:
        return
    from neural_trade.training.unsigned import fit_unsigned_head

    fit_unsigned_head(base_model, cfg, prepared.X_train, prepared.unsigned_train)


def preflight_summary(record: Mapping[str, Any]) -> Dict[str, Any]:
    """What a screen row keeps of a preflight record (NT-338): the mode, the verdict, the census's status and cache
    state, why the maths did not run, the effective check's size, every finding, and the cost. The per-field rows of
    the effective check stay out (a screen writes no ``preflight.json``)."""
    census = record.get("census") or {}
    effective = record.get("effective_config") or {}
    return {"mode": record.get("mode"), "ran": record.get("ran", True), "passed": record.get("passed"),
            "census": {k: census[k] for k in ("status", "cached", "key", "knobs", "shared_from", "reason",
                                              "retried", "waited_for_lock") if k in census},
            "maths_skipped": record.get("maths_skipped"),
            "effective_fields": effective.get("checked_fields"), "warnings": record.get("warnings", 0),
            "findings": list(record.get("findings") or []), "seconds": record.get("seconds"),
            # NT-365: present only when the machine (memory) stopped the census, so a row tells it from a finding
            **({"infrastructure_error": True} if record.get("infrastructure_error") else {})}


def _screen_preflight(cfg: Config, requested: Mapping[str, Any], model, optimizer_pair, callbacks,
                      calib_result: Optional[Mapping[str, Any]], calibrate: bool) -> Dict[str, Any]:
    """The training preflight of one screen trial (NT-338), where ``train_and_evaluate`` runs it: after the model, the
    optimizers, the loss-weight calibration, ``ABLATE_LAMBDAS`` and the callbacks exist, before the first step. The
    effective-configuration check and the knob census; not the mathematics (:data:`SCREEN_MATHS_SKIPPED`). Returns the
    row's summary (:func:`preflight_summary`); under ``PREFLIGHT: block`` a violation raises ``PreflightError``, which
    carries the record."""
    from neural_trade.training import preflight

    record = preflight.gate(cfg, requested, model, optimizer_pair, run_context=None, callbacks=callbacks,
                            calib_lambdas=calib_result, calibrated=bool(calibrate), trains=True, maths=False,
                            maths_skipped=SCREEN_MATHS_SKIPPED)
    return preflight_summary(record)


def _prepare_trial_data(cfg: Config, cache: Dict[str, Any]) -> _PreparedTrial:
    """Load (cached by :func:`data_key`), window (cached) and split/scale/normalise (per trial,
    cheap) ``cfg``'s data, and build its train/val ``tf.data.Dataset``s. Shared by the fresh
    (:func:`_run_trial_light`) and reused-graph (:class:`_TrialGroup`) paths."""
    from neural_trade.data.processor import DataProcessor
    from neural_trade.data.datasets import create_datasets

    t0 = time.perf_counter()
    _load_cached(cfg, cache)
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    X_seq, y_seq, last_close_seq, extended_trends, X_model = _windowed_cached(cfg, cache)
    dp = DataProcessor(cfg)
    wkey = _window_key(cfg)
    dp._plan, dp._lo = cache.get("plan:" + wkey, (None, None))
    (X_train_seq, y_train_scaled, last_close_train, extended_trends_train,
     X_test_seq, y_test_scaled, last_close_test, extended_trends_test,
     y_train, y_test, target_scaler) = dp.prepare_datasets_from_windows(X_seq, y_seq, last_close_seq,
                                                                        extended_trends, X_model=X_model,
                                                                        context=cache.get("ctx:" + wkey),
                                                                        unsigned=_unsigned_cached(cfg, cache, wkey))
    val_block = dp.val_block
    labels = dp.unsigned_labels   # NT-320: None without the head
    train_ds, val_ds = create_datasets(cfg, X_train_seq, y_train_scaled, last_close_train,
                                       extended_trends_train, val_block["X"], val_block["y_scaled"],
                                       val_block["last_close"], val_block["extended_trends"],
                                       **({"unsigned_train": labels["train"], "unsigned_test": labels["val"]}
                                          if labels else {}))
    t_prep = time.perf_counter() - t1
    return _PreparedTrial(train_ds, val_ds, val_block, target_scaler, y_train, int(X_train_seq.shape[0]),
                          t_load, t_prep, X_train=X_train_seq, last_close_train=last_close_train,
                          unsigned_train=labels["train"] if labels else None)


def _skip_kwargs(spec: ScreenSpec) -> Dict[str, int]:
    """The clip rule's skip of ``spec`` as the keyword the trial functions take (NT-444, :meth:`ScreenSpec.clip_skip`)."""
    unit, n = spec.clip_skip()
    return {"clip_skip_epochs": n} if unit == "epochs" else {"clip_skip_updates": n}


def _clip_sampler(cfg: Config, clip_skip_epochs: Optional[int], clip_skip_updates: Optional[int]) -> _GradNormSampler:
    """A trial's sampler: the skip given, or :data:`DEFAULT_CLIP_SKIP_UPDATES` updates when neither is (NT-444)."""
    if clip_skip_epochs is None and clip_skip_updates is None:
        clip_skip_updates = DEFAULT_CLIP_SKIP_UPDATES
    return _GradNormSampler(cfg.GRAD_CLIP_NORM, clip_skip_epochs=clip_skip_epochs, clip_skip_updates=clip_skip_updates)


def _run_trial_light(cfg: Config, cache: Dict[str, Any], *, calibrate: bool,
                     clip_skip_epochs: Optional[int] = None, clip_skip_updates: Optional[int] = None
                     ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Train ``cfg`` on the light, FRESH-MODEL-PER-TRIAL path and return
    ``(health, direction_auc, timings)`` (the phase-1 path, NT-088; still used when
    ``run.reuse_graph: false`` and, for tests, whenever ``run_trial``/``run_screen`` is given an
    explicit ``trainer``). Data (load + preprocess + the DATA_END slice) AND its windows
    (:func:`_windowed_cached`) are cached in ``cache`` by :func:`data_key`, so many trials that share a
    data key pay both costs once per process; only the fold split / scaling / normalisation (cheap, no
    per-bar loop) and the model itself are built fresh per trial. ``timings`` has ``load_s`` (the
    cached-or-not data load), ``prep_s`` (windowing, cached-or-not, plus the per-trial
    split/scale/normalise), ``build_s`` (``Models.build`` + optimizers + compile only), ``train_s``
    (``fit``), ``score_s`` (health + direction AUC + the output checks, NT-358) and ``epoch_s`` (a list of per-epoch wall-clock
    seconds, :class:`_EpochTimer`). ``health["preflight"]`` is the trial's preflight (:func:`_screen_preflight`;
    :func:`run_trial` moves it to the row); a blocking violation raises ``PreflightError`` before training."""
    from neural_trade.registries.models import Models
    from neural_trade.training import preflight
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.training.lambda_calibration import calibrate_loss_weights
    from neural_trade.training.lambdas import ablate
    from neural_trade.training.optim import build_optimizers
    from neural_trade.training.reset import reset_stateful_rngs, seeded_stochastic_layers
    from neural_trade.utils.seeding import seed_everything, set_arithmetic_rewrite

    # Forced here, not only in ScreenSpec.base() (QA repair round 1): a `cfg` built any other way
    # (a test, a direct call) must still get a resettable dropout/noise stream - see training/reset.py.
    cfg = cfg.copy(SEEDED_STOCHASTIC_LAYERS=True)
    requested = preflight.requested_of(cfg)   # NT-338: the trial as requested, before anything is built
    seed_everything(int(cfg.SEED))
    # NT-074: trainer.py and Predictor already set this per run (utils/seeding.py); screen.py never
    # did, so every screen trial built its graph under Grappler's default arithmetic_optimization
    # (ON), whose non-reproducible float reassociation on a multi-series (OHLCV) graph is most of the
    # residual bit-for-bit gap between a reused-group trial and an independent fresh run of the same
    # config and seed.
    set_arithmetic_rewrite(cfg)
    prepared = _prepare_trial_data(cfg, cache)
    train_ds, val_ds, val_block, target_scaler, y_train = (prepared.train_ds, prepared.val_ds,
                                                           prepared.val_block, prepared.target_scaler,
                                                           prepared.y_train)

    t2 = time.perf_counter()
    with seeded_stochastic_layers():
        base_model = Models.build(cfg.MODEL_NAME, cfg)
    _fit_trunk_norm(cfg, base_model, prepared)  # NT-305; nothing runs when the switch is off
    _fit_direction_skip(cfg, base_model, prepared)  # NT-307; nothing runs at the defaults
    _fit_unsigned_head(cfg, base_model, prepared)  # NT-320; nothing runs without the head
    optimizer_pair = build_optimizers(cfg)
    pred_scale = np.std(y_train) if np.std(y_train) > 0 else 1.0
    pred_mean = np.mean(y_train)
    custom_model = CustomTrainModel(base_model=base_model, pred_scale=pred_scale, pred_mean=pred_mean,
                                    lambda_point=cfg.LAMBDA_POINT, lambda_local_trend=cfg.LAMBDA_LOCAL_TREND,
                                    lambda_global_trend=cfg.LAMBDA_GLOBAL_TREND,
                                    lambda_extended_trend=cfg.LAMBDA_EXTENDED_TREND, lambda_dir=cfg.LAMBDA_DIR,
                                    config=cfg, indicator_optimizer=optimizer_pair.indicator,
                                    inputs=base_model.inputs, outputs=base_model.outputs)
    # Explicit, controlled dropout-generator reset (NT-092): see training/reset.py's module doc.
    # Called here too (not just from the reuse path) so a fresh trial and a later reused trial of the
    # exact same seed draw the identical dropout stream (acceptance 2), rather than relying on
    # whatever construction-order seed Keras assigned this fresh model's Dropout layers internally.
    reset_stateful_rngs(custom_model, int(cfg.SEED))
    calib_result = None
    if calibrate:
        calib_result = calibrate_loss_weights(custom_model, train_ds, cfg, prepared.n_train)
    if cfg.ABLATE_LAMBDAS:
        ablate(custom_model, cfg.ABLATE_LAMBDAS)
    custom_model.compile(optimizer=optimizer_pair.main)
    t_build = time.perf_counter() - t2

    sampler = _clip_sampler(cfg, clip_skip_epochs, clip_skip_updates)
    epoch_timer = _EpochTimer()
    try:
        pf_summary = _screen_preflight(cfg, requested, custom_model, optimizer_pair, [sampler, epoch_timer],
                                       calib_result, calibrate)
    except preflight.PreflightError:
        tf.keras.backend.clear_session()   # as after a trained trial: the next trial builds into a clean session
        raise
    t3 = time.perf_counter()
    history = custom_model.fit(train_ds, validation_data=val_ds, epochs=int(cfg.EPOCHS),
                               callbacks=[sampler, epoch_timer], verbose=0)
    t_train = time.perf_counter() - t3

    t4 = time.perf_counter()
    health = _health_from_history(history, sampler, cfg, custom_model)
    _note_calib_failure(health, calib_result)
    health["preflight"] = pf_summary
    auc = _direction_auc(custom_model, val_block, cfg, target_scaler)
    health["output_checks"] = _output_checks(custom_model, val_block, cfg)   # NT-358: once, at the trial's end
    t_score = time.perf_counter() - t4
    tf.keras.backend.clear_session()
    return health, auc, {"load_s": prepared.load_s, "prep_s": prepared.prep_s, "build_s": t_build,
                         "train_s": t_train, "score_s": t_score, "epoch_s": list(epoch_timer.epoch_s)}


# ------------------------------------------------------------------ phase 2: reused-graph trials
class _TrialGroup:
    """One structural group's persistent apparatus (NT-092 phase 2): the model, both optimizers and
    the compiled ``train_function``/``test_function`` are built ONCE, from the group's first trial,
    and reused by every later trial that shares its :func:`structural_key`. A trial only resets:

    - the model's WEIGHTS (a throwaway model built fresh with ``Models.build`` at the trial's seed,
      copied in with ``set_weights`` - cheap, no tracing: tracing happens inside ``fit()``'s first
      call, not at construction);
    - every RESETTABLE stochastic layer's random state (:func:`reset_stateful_rngs`, from the trial's
      seed) - dropout, MultiHeadAttention's internal dropout and ``VacuumSaturationNoise``, all built
      under :func:`seeded_stochastic_layers` (``Config.SEEDED_STOCHASTIC_LAYERS``, forced ``True`` for
      every screen trial by ``_run_trial_light``/this class, never by the normal training path);
      QA repair round 1: without this, Keras 2.10's default legacy-stateful dropout and the noise
      layer's unseeded ``tf.random.normal`` have no Python-visible state to reset at all, so a reused
      trial's stochastic draws silently continued the group's PREVIOUS trial instead of its own seed
      (see ``training/reset.py``'s module doc for the full story);
    - both optimizers' internal state (moments, ``iterations``): every optimizer variable assigned to
      zero;
    - the continuous hyperparameters (:data:`CONTINUOUS_FIELDS`): LR and the Adam betas via the
      Keras optimizer hyper properties, INDICATOR_LR_MULT via the indicator optimizer's own
      ``learning_rate``, GRAD_CLIP_NORM via ``custom_model.grad_clip_norm``, every LAMBDA_* via
      ``custom_model.set_lambda_values``;
    - calibration (``run.calibrate``) and ``ABLATE_LAMBDAS``, exactly as the fresh path applies them
      (structural: every trial in a group shares the same ``ABLATE_LAMBDAS``, see CONTINUOUS_FIELDS's
      docstring, but calibration still re-samples per trial since the data/lambdas differ).

    Never rebuilt or re-``compile``d between trials, so ``custom_model.fit()``'s first call after the
    group's first trial reuses the already-traced graph instead of retracing it."""

    def __init__(self, first_cfg: Config):
        from neural_trade.registries.models import Models
        from neural_trade.training.custom_model import CustomTrainModel
        from neural_trade.training.optim import build_optimizers
        from neural_trade.training.reset import seeded_stochastic_layers
        from neural_trade.utils.seeding import set_arithmetic_rewrite

        # Forced here too (QA repair round 1): see _run_trial_light's identical comment.
        first_cfg = first_cfg.copy(SEEDED_STOCHASTIC_LAYERS=True)
        self.key = structural_key(first_cfg)
        set_arithmetic_rewrite(first_cfg)  # NT-074: see _run_trial_light's identical comment.
        with seeded_stochastic_layers():
            base_model = Models.build(first_cfg.MODEL_NAME, first_cfg)
        optimizer_pair = build_optimizers(first_cfg)
        self.optimizer_pair = optimizer_pair
        self.custom_model = CustomTrainModel(
            base_model=base_model, pred_scale=1.0, pred_mean=0.0,
            lambda_point=first_cfg.LAMBDA_POINT, lambda_local_trend=first_cfg.LAMBDA_LOCAL_TREND,
            lambda_global_trend=first_cfg.LAMBDA_GLOBAL_TREND,
            lambda_extended_trend=first_cfg.LAMBDA_EXTENDED_TREND, lambda_dir=first_cfg.LAMBDA_DIR,
            config=first_cfg, indicator_optimizer=optimizer_pair.indicator,
            inputs=base_model.inputs, outputs=base_model.outputs)
        self.custom_model.compile(optimizer=optimizer_pair.main)
        self._probe = None   # NT-358: the output probe of this group's model, built at its first trial's end

    def _reset_optimizer(self, optimizer) -> None:
        for var in optimizer.variables():
            var.assign(tf.zeros_like(var))

    def _reset_continuous(self, cfg: Config) -> None:
        from neural_trade.training.lambdas import CONFIG_NAME_OF_KEY

        main, indicator = self.optimizer_pair.main, self.optimizer_pair.indicator
        main.learning_rate = float(cfg.LR)
        if hasattr(main, "beta_1"):
            main.beta_1 = float(cfg.ADAM_BETA1)
        if hasattr(main, "beta_2"):
            main.beta_2 = float(cfg.ADAM_BETA2)
        indicator.learning_rate = float(cfg.LR) * float(cfg.INDICATOR_LR_MULT)
        if hasattr(indicator, "beta_1"):
            indicator.beta_1 = float(cfg.ADAM_BETA1)
        if hasattr(indicator, "beta_2"):
            indicator.beta_2 = float(cfg.ADAM_BETA2)
        self.custom_model.grad_clip_norm = float(getattr(cfg, "GRAD_CLIP_NORM", 0.0) or 0.0)
        self.custom_model.set_lambda_values(**{f"lambda_{key}": float(getattr(cfg, name))
                                               for key, name in CONFIG_NAME_OF_KEY.items()
                                               # NT-320: the unsigned weight only on a model with the head
                                               if key != "unsigned" or self.custom_model._unsigned is not None})

    def run_one(self, cfg: Config, cache: Dict[str, Any], *, calibrate: bool,
               clip_skip_epochs: Optional[int] = None, clip_skip_updates: Optional[int] = None
               ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        """Reset this group's model/optimizers to ``cfg``'s seed and continuous values, train and
        score - same return shape as :func:`_run_trial_light`. ``build_s`` here is the cost of the
        throwaway shadow model (fresh initial weights only, never traced or fit - measured at about
        0.7s on this machine's CPU, NOT the ~12s trace cost the plan measured); the wall this saves
        versus the fresh path shows up in ``train_s`` and the total wall from the group's second
        trial on, not in ``build_s`` being zero (docs/RUNBOOK.md 'Screen mode' has the measured
        numbers)."""
        from neural_trade.registries.models import Models
        from neural_trade.training import preflight
        from neural_trade.training.lambda_calibration import calibrate_loss_weights
        from neural_trade.training.lambdas import ablate
        from neural_trade.training.reset import reset_stateful_rngs, seeded_stochastic_layers
        from neural_trade.utils.seeding import seed_everything, set_arithmetic_rewrite

        # Forced here too (QA repair round 1): see _run_trial_light's identical comment.
        cfg = cfg.copy(SEEDED_STOCHASTIC_LAYERS=True)
        assert structural_key(cfg) == self.key, "run_one called with a config outside this group"
        requested = preflight.requested_of(cfg)   # NT-338: the trial as requested, before anything is reset
        seed_everything(int(cfg.SEED))
        set_arithmetic_rewrite(cfg)  # NT-074: explicit per trial too (global option; defence in depth).
        prepared = _prepare_trial_data(cfg, cache)

        t2 = time.perf_counter()
        with seeded_stochastic_layers():
            fresh = Models.build(cfg.MODEL_NAME, cfg)  # cheap: initial weights only, never traced/fit
        self.custom_model.base_model.set_weights(fresh.get_weights())
        _fit_trunk_norm(cfg, self.custom_model.base_model, prepared)  # NT-305, after the weight reset
        _fit_direction_skip(cfg, self.custom_model.base_model, prepared)  # NT-307, after the weight reset
        _fit_unsigned_head(cfg, self.custom_model.base_model, prepared)  # NT-320, after the weight reset
        reset_stateful_rngs(self.custom_model, int(cfg.SEED))
        self._reset_optimizer(self.optimizer_pair.main)
        self._reset_optimizer(self.optimizer_pair.indicator)
        self._reset_continuous(cfg)
        # NT-338: the model holds THIS trial's Config. Its continuous values live in variables (reset above) and its
        # structural ones equal the group's, so nothing it reads changes; the preflight's effective-configuration
        # check then compares the trial's request with what the model holds, not with the group's first trial.
        self.custom_model.config = cfg
        pred_scale = np.std(prepared.y_train) if np.std(prepared.y_train) > 0 else 1.0
        pred_mean = np.mean(prepared.y_train)
        self.custom_model.pred_scale.assign(float(pred_scale))
        self.custom_model.pred_mean.assign(float(pred_mean))
        calib_result = None
        if calibrate:
            calib_result = calibrate_loss_weights(self.custom_model, prepared.train_ds, cfg, prepared.n_train)
        if cfg.ABLATE_LAMBDAS:
            ablate(self.custom_model, cfg.ABLATE_LAMBDAS)
        t_build = time.perf_counter() - t2

        sampler = _clip_sampler(cfg, clip_skip_epochs, clip_skip_updates)
        epoch_timer = _EpochTimer()
        pf_summary = _screen_preflight(cfg, requested, self.custom_model, self.optimizer_pair, [sampler, epoch_timer],
                                       calib_result, calibrate)
        t3 = time.perf_counter()
        history = self.custom_model.fit(prepared.train_ds, validation_data=prepared.val_ds,
                                        epochs=int(cfg.EPOCHS), callbacks=[sampler, epoch_timer], verbose=0)
        t_train = time.perf_counter() - t3

        t4 = time.perf_counter()
        health = _health_from_history(history, sampler, cfg, self.custom_model)
        _note_calib_failure(health, calib_result)
        health["preflight"] = pf_summary
        auc = _direction_auc(self.custom_model, prepared.val_block, cfg, prepared.target_scaler)
        if self._probe is None and _output_checks_skip_reason(cfg) is None:
            # NT-358: the group's model, so its probe is built (and traced) once per group; NT-423: not when skipped
            from neural_trade.training.monitor import build_output_probe

            try:
                self._probe = build_output_probe(self.custom_model)
            except Exception:
                self._probe = None   # _output_checks records the error
        health["output_checks"] = _output_checks(self.custom_model, prepared.val_block, cfg, probe=self._probe)
        t_score = time.perf_counter() - t4
        return health, auc, {"load_s": prepared.load_s, "prep_s": prepared.prep_s, "build_s": t_build,
                             "train_s": t_train, "score_s": t_score, "epoch_s": list(epoch_timer.epoch_s)}


# ------------------------------------------------------------------ rules
def _fmt_share(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.4f}"


def apply_rules(health: Mapping[str, Any], rules: Mapping[str, Any], *,
                notes: Optional[List[str]] = None,
                unjudged: Optional[List[str]] = None) -> Tuple[bool, List[str]]:
    """(passed, reasons) of the pre-registered ``rules:`` block against one trial's health numbers.

    ``notes`` (NT-423), when given, receives what the rules could not judge, without failing the trial: with the
    ``output_checks`` rule on, a trained trial's health that carries no ``output_checks`` record (a trainer that does
    not run them: :func:`run_trial`'s ``trainer=``), and checks that were skipped (``MONITOR_MODE: off``, a thresholds
    file with ``enabled: false``). Both are also logged as a warning. :func:`run_trial` writes them into the row's
    ``notes``. A health of ``{}`` (a trial the preflight stopped before training) has nothing to note.

    The clip rule (NT-444) judges :func:`clip_fields`' ``judged_share``: the larger group's clipped share of a row
    since NT-444 (a share of the finite judged updates), the joint-norm share of a stored row before it (judged as it
    was). A trial since NT-444 whose share could not be judged (no update after the skip, no finite judged update,
    counters that cannot be read: ``clip_rule.not_judged``) does not
    fail on this rule: ``notes`` gets "clipped share not judged: <why>", and ``unjudged``, when given, the rule's name
    (:func:`run_trial` writes it into the row's ``unjudged_rules``; :class:`ScreenReport` counts such a row apart from
    the passed ones)."""
    reasons: List[str] = []
    if rules.get("finite", True) and not health.get("finite", False):
        reasons.append("non-finite value in the training history")
    if "max_nonfinite_grad_steps" in rules and health.get("nonfinite_grad_steps", 0) > rules["max_nonfinite_grad_steps"]:
        reasons.append(f"nonfinite_grad_steps {health['nonfinite_grad_steps']} > {rules['max_nonfinite_grad_steps']}")
    if "max_clipped_share" in rules:
        clip = clip_fields(health)
        share, limit = clip["judged_share"], rules["max_clipped_share"]
        if share is not None and share > limit:
            if clip["basis"] == "groups":
                judged, nonfinite = clip["clip_judged_updates"], clip["clip_judged_nonfinite_updates"]
                of = (f"{judged} judged updates" if nonfinite is None   # a row before the ruling of 2026-12-23
                      else f"{judged - nonfinite} finite judged updates ({judged} judged, {nonfinite} non-finite)")
                reasons.append(f"clipped_share_larger_group {share:.4f} > {limit} (main "
                               f"{_fmt_share(clip['clipped_share_main'])}, indicator "
                               f"{_fmt_share(clip['clipped_share_indicator'])} of {of}; a lower bound of the share on "
                               "which either group was scaled down)")
            else:   # a stored row before NT-444: its own rule, its own text
                reasons.append(f"clipped_share {share:.4f} > {limit}")
        elif share is None and clip["basis"] == "groups" and clip["not_judged"]:
            note = f"clipped share not judged: {clip['not_judged']}"
            logger.warning("screen rules: %s", note)
            if notes is not None:
                notes.append(note)
            if unjudged is not None:
                unjudged.append("max_clipped_share")
    if "min_train_loss_drop" in rules:
        drop = health.get("train_loss_drop")
        if drop is None or drop < rules["min_train_loss_drop"]:
            reasons.append(f"train_loss_drop {drop} < {rules['min_train_loss_drop']}")
    term_share = health.get("max_term_share")
    if "max_term_share" in rules and term_share is not None and term_share > rules["max_term_share"]:
        reasons.append(f"max_term_share {term_share:.4f} > {rules['max_term_share']}")
    # NT-390: masked loss terms, from the guard sites' own counters (independent of TRAIN_METRICS_EVERY)
    max_masked = rules.get("max_masked_steps", DEFAULT_MAX_MASKED_STEPS)
    if max_masked is not None:
        for what, key in (("training steps", "masked_steps"), ("validation batches", "val_masked_steps")):
            over = {site: n for site, n in (health.get(key) or {}).items() if n > max_masked}
            if over:
                sites = ", ".join(f"{site} {n}" for site, n in sorted(over.items(), key=lambda kv: (-kv[1], kv[0])))
                reasons.append(f"masked {what} per guard site > {max_masked}: {sites}")
    # NT-358: the trial's output statistics against the monitor's thresholds
    checks = health.get("output_checks")
    if rules.get("output_checks", True) and health:
        note = None
        if not checks:
            note = ("output checks not recorded: the trial's health has no output_checks while the rule is on; "
                    "the trial was judged without them")
        elif checks.get("skipped"):
            note = f"output checks skipped: {checks['skipped']}"
        if note is not None:
            logger.warning("screen rules: %s", note)
            if notes is not None:
                notes.append(note)
    if rules.get("output_checks", True) and checks:
        if checks.get("error"):
            reasons.append(f"output checks could not run: {checks['error']}")
        for name in checks.get("fired") or []:
            d = (checks.get("detectors") or {}).get(name) or {}
            reasons.append(f"output check {name}: {d.get('value')} {'>' if d.get('op') == 'gt' else '<'} "
                           f"{d.get('threshold')} ({d.get('detail')}; thresholds {checks.get('thresholds_file')})")
    return (not reasons, reasons)


# ------------------------------------------------------------------ running a screen
@dataclass
class ScreenReport:
    name: str
    results_path: str
    n_trials: int
    ran: int = 0
    skipped: int = 0
    passed: int = 0
    failed: int = 0
    noted: int = 0          # NT-436: trials run here whose row carries notes (what the rules could not judge)
    notes: Dict[str, int] = field(default_factory=dict)   # each note's text -> how many of those rows carry it
    # NT-444: trials that failed no rule but that a rule could not judge (``unjudged_rules``: the clip rule with no
    # judged update), counted apart from ``passed``: passed + failed + not_judged == ran
    not_judged: int = 0
    unjudged_rules: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "results_path": self.results_path, "n_trials": self.n_trials,
                "ran": self.ran, "skipped": self.skipped, "passed": self.passed, "failed": self.failed,
                "not_judged": self.not_judged, "unjudged_rules": dict(self.unjudged_rules),
                "noted": self.noted, "notes": dict(self.notes)}

    def count(self, row: Mapping[str, Any]) -> None:
        """Count one row this call wrote: passed, failed or not judged (NT-444: it failed no rule, but a rule could
        not judge it), and its notes (NT-436)."""
        self.ran += 1
        unjudged = list(row.get("unjudged_rules") or [])
        if row["passed"] and unjudged:
            self.not_judged += 1
            for rule in unjudged:
                self.unjudged_rules[str(rule)] = self.unjudged_rules.get(str(rule), 0) + 1
        else:
            self.passed += int(bool(row["passed"]))
            self.failed += int(not row["passed"])
        row_notes = row.get("notes") or []
        if row_notes:
            self.noted += 1
            for note in row_notes:
                self.notes[str(note)] = self.notes.get(str(note), 0) + 1

    def summary_line(self) -> str:
        """One line for the log: the counts, and how many trials were judged with notes (NT-436)."""
        line = (f"screen {self.name}: ran {self.ran} of {self.n_trials} trials ({self.skipped} already done): "
                f"{self.passed} passed, {self.failed} failed")
        if self.not_judged:
            line += (f", {self.not_judged} not judged (they failed no rule, but "
                     + ", ".join(f"{rule} could not judge {n}" for rule, n in sorted(self.unjudged_rules.items()))
                     + ")")
        if self.noted:
            line += (f"; {self.noted} of the {self.ran} trials were judged with notes: "
                     + "; ".join(f"{n} x {text}" for text, n in sorted(self.notes.items(), key=lambda kv: -kv[1])))
        return line


def _blocked_by_machine(row: Mapping[str, Any]) -> bool:
    """Whether a result row's preflight says the machine stopped its census (NT-365: ``preflight.infrastructure_error``,
    :func:`preflight_summary`). Such a row is not a result about its configuration: a resume runs the trial again
    (NT-401, :func:`_finished_keys`) and a later row of the same trial replaces it (:func:`merge_results`)."""
    from neural_trade.training.preflight import stopped_by_machine

    pf = row.get("preflight")
    return isinstance(pf, Mapping) and stopped_by_machine(pf)


def _existing_keys(path: Path) -> set:
    """The ``trial_key``s recorded in ``path`` as done: every row's, except a row the machine blocked (NT-401,
    :func:`_blocked_by_machine`), unless the same trial has another row that it did not block."""
    keys = set()
    for row in _read_jsonl(path):
        key = row.get("trial_key")
        if key is not None and not _blocked_by_machine(row):
            keys.add(key)
    return keys


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _shard_result_path(out_dir: Path, shard: Optional[Tuple[int, int]]) -> Path:
    """The file THIS process appends to: the plain, unsharded ``results.jsonl`` when ``shard`` is
    ``None``, or its own ``results.shard-{i}-of-{N}.jsonl`` (0-indexed) when running as one of ``N``
    ``--shard`` processes, so concurrent shards never append to the same file (previously they all
    wrote ``results.jsonl``, risking interleaved/corrupted lines)."""
    if shard is None:
        return out_dir / RESULTS_FILE
    i, n = shard
    return out_dir / f"results.shard-{i}-of-{n}.jsonl"


def _shard_glob(out_dir: Path, n: int) -> List[Path]:
    return sorted(out_dir.glob(f"results.shard-*-of-{n}.jsonl"))


def merge_results(store="runs", name: Optional[str] = None, *, n: Optional[int] = None) -> List[Dict[str, Any]]:
    """Every row of screen ``name``'s results, merged across its shard files
    (``results.shard-{i}-of-{N}.jsonl``) and a plain ``results.jsonl`` (an unsharded run), de-duplicated
    by ``trial_key`` (first file wins, except that a row the machine blocked gives way to a later row of the same
    trial that it did not block, NT-401). Used for resumability (a shard skips a trial any shard already
    finished) and for reporting total progress across concurrently running ``--shard`` processes. ``n``
    restricts the shard files read to one shard count (glob ``results.shard-*-of-{n}.jsonl``); omitted,
    every shard file present is read (``results.shard-*-of-*.jsonl``)."""
    out_dir = Path(store) / "screens" / str(name)
    paths: List[Path] = []
    plain = out_dir / RESULTS_FILE
    if plain.is_file():
        paths.append(plain)
    paths += _shard_glob(out_dir, n) if n is not None else sorted(out_dir.glob("results.shard-*-of-*.jsonl"))
    rows: Dict[Any, Dict[str, Any]] = {}
    for path in paths:
        for row in _read_jsonl(path):
            key = row.get("trial_key")
            # NT-401: a row the machine blocked gives way to a later row of the same trial (its resumed re-run)
            if key not in rows or (_blocked_by_machine(rows[key]) and not _blocked_by_machine(row)):
                rows[key] = row
    merged = list(rows.values())
    _report_variance_context_mix(str(name), merged)
    return merged


def _row_variance_context(row: Mapping[str, Any]) -> bool:
    """Whether a result row trained with the variance-context channels; a row written before NT-323 has no
    ``variance_context`` field and trained with Config's old default (:data:`STORED_CONFIG_FILL`, false)."""
    return bool(row.get("variance_context", STORED_CONFIG_FILL["VARIANCE_CONTEXT"]))


def _report_variance_context_mix(name: str, rows: Sequence[Mapping[str, Any]]) -> None:
    """Warn (NT-345) when a screen's rows mix trials trained with and without the variance-context channels:
    their numbers are not comparable, and before NT-345 a resume across the D-073 default change left exactly
    this mix (every trial run again under new keys). :func:`run_screen` now refuses that resume; this reports a
    directory that is already mixed, or one whose spec varies ``VARIANCE_CONTEXT`` on purpose."""
    with_ctx = sum(_row_variance_context(r) for r in rows)
    without = len(rows) - with_ctx
    if with_ctx and without:
        logger.warning("[screen %s] the results mix the variance context: %d rows trained with it and %d without "
                       "(NT-345); compare only rows of one value (each row's 'variance_context')",
                       name, with_ctx, without)


def _recorded_variance_context(record: Mapping[str, Any]) -> bool:
    """The ``VARIANCE_CONTEXT`` a stored spec record says its trials trained with: ``effective`` when the
    record has it (written since NT-323); otherwise (a record written before NT-323) the record's own override,
    else Config's default of that time (:data:`STORED_CONFIG_FILL`, false)."""
    effective = record.get("effective")
    if isinstance(effective, Mapping) and "VARIANCE_CONTEXT" in effective:
        return bool(effective["VARIANCE_CONTEXT"])
    overrides = record.get("overrides") or {}
    return bool(overrides.get("VARIANCE_CONTEXT", STORED_CONFIG_FILL["VARIANCE_CONTEXT"]))


#: the six default changes of D-073 (the hygiene bundle, NT-323), named by the NT-345/NT-360 refusal. Not every key
#: of :data:`STORED_CONFIG_FILL`: that table also holds old values of later default changes (NT-360 point 4).
D073_DEFAULT_CHANGES = ("DIRECTION_SKIP_INIT", "DIRECTION_SKIP_STANDARDIZE", "DIRECTION_DEEP_ZERO_INIT",
                        "VARIANCE_CONTEXT", "TRUNK_INPUT_NORM", "LAMBDA_EXTENDED_TREND")


def _check_recorded_variance_context(spec: "ScreenSpec", out_dir: Path, value: bool) -> None:
    """Refuse (NT-345) to resume a screen directory whose stored spec record(s) say the trials trained with
    another ``VARIANCE_CONTEXT`` than ``value`` (this spec's :meth:`ScreenSpec.base`). The trial key is the
    config's hash, so such a resume found none of the stored trials, trained every one again with the other
    value and left both sets in the results under a record that is wrong for the new rows. Every record in the
    directory is checked, not only this spec's hash: one screen name holds one base value. A directory holding any
    record written before NT-323 (no ``effective``) is refused whatever the spec pins (NT-360): no spec gives its
    trial keys back. Called before anything is written."""
    mismatched: List[str] = []
    legacy: List[str] = []
    stored: Optional[bool] = None
    legacy_value: Optional[bool] = None
    for path in sorted(out_dir.glob("spec-*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ScreenError(f"{spec.where()}: cannot read the stored spec record {path} ({exc}); it is needed to "
                              "check what the stored trials trained with (NT-345)") from exc
        if not isinstance(record, Mapping):
            raise ScreenError(f"{spec.where()}: the stored spec record {path} is not a JSON object (NT-345)")
        recorded = _recorded_variance_context(record)
        if not isinstance(record.get("effective"), Mapping):
            legacy.append(path.name)
            legacy_value = recorded
        elif recorded != value:
            mismatched.append(path.name)
            stored = recorded
    if not (legacy or mismatched):
        return
    n_rows = len(merge_results(out_dir.parent.parent, out_dir.name))
    if legacy:
        # NT-360: a record written before NT-323 (no ``effective``) hashed its trial keys against the defaults of
        # that time, and config_identity hashes only the fields that differ from TODAY's default: pinning the old
        # values puts into the hash keys the old hashes left out, so no spec gives the stored keys back. Refused
        # whatever this spec pins and whatever its hash: a pinned spec would pass a value check and train every
        # trial again beside the stored ones under a second record.
        raise ScreenError(
            f"{spec.where()}: cannot resume screen {spec.name!r} in {out_dir}: its record(s) {', '.join(legacy)} "
            f"predate NT-323 (no 'effective'; the stored trials, {n_rows} rows, trained with VARIANCE_CONTEXT: "
            f"{'true' if legacy_value else 'false'}), so this screen cannot resume: its trial keys were hashed against "
            "the defaults of that time, and no pin in the spec's overrides gives them back (pinning VARIANCE_CONTEXT, "
            "or all of D-073's default changes ("
            + ", ".join(f"{k}: {STORED_CONFIG_FILL[k]!r}" for k in D073_DEFAULT_CHANGES)
            + "), would train every trial again beside the stored ones; NT-345, NT-360). Run it under a new screen "
            "name.")
    yaml_bool = "true" if stored else "false"
    raise ScreenError(
        f"{spec.where()}: cannot resume screen {spec.name!r} in {out_dir}: its record(s) {', '.join(mismatched)} say "
        f"the stored trials ({n_rows} rows) trained with VARIANCE_CONTEXT: {yaml_bool}, but this spec trains with "
        f"VARIANCE_CONTEXT: {'true' if value else 'false'} (Config's default is true since D-073). A resume would "
        "train every trial again under new keys and mix both sets in one screen (NT-345). To resume as recorded, pin "
        f"VARIANCE_CONTEXT: {yaml_bool} in the spec's overrides; to train the other way, run under a new screen name. "
        "A stored trial is skipped only when its whole Config matches (its key is the config hash), so any other "
        "default changed since the record also makes it train again.")


def _result_paths(out_dir: Path) -> List[Path]:
    """Every results file of a screen directory: the plain ``results.jsonl`` and every shard file, whatever its shard
    count (NT-091: the trial key is the configuration's identity, not its place in a partition, so a run with any
    ``--shard i/N``, or none, finds the rows of a run with another)."""
    paths = [out_dir / RESULTS_FILE] if (out_dir / RESULTS_FILE).is_file() else []
    return paths + sorted(out_dir.glob("results.shard-*-of-*.jsonl"))


def _row_identity(row: Mapping[str, Any], base: Config) -> Optional[str]:
    """The identity (:func:`config_hash`) of the configuration a row records, recomputed with today's rule (NT-093):
    ``base`` (the base Config the row trained on, :func:`_recorded_base`) with the row's ``config_diff``, ``seed`` and ``data_end``, as
    :func:`build_trials` builds a trial. None when the row lacks them or they no longer make a valid Config (a field
    removed or tightened since: the trial then runs again)."""
    diff, seed = row.get("config_diff"), row.get("seed")
    if not isinstance(diff, Mapping) or seed is None:
        return None
    field_specs = Config.field_specs()
    overrides = {k: _snap(k, v, field_specs) for k, v in diff.items()}
    overrides["SEED"] = int(seed)
    if row.get("data_end") is not None:
        overrides["DATA_END"] = row["data_end"]
    try:
        return config_hash(base.copy(**overrides))
    except (InvalidConfigurationError, ValueError, TypeError):
        return None


BASE_RECORD = "base-{}.json"   # NT-093: the resolved base configuration a screen's rows trained with, by its hash


def _resolved_base(base: Config) -> Dict[str, Any]:
    """Every field of a spec's resolved base Config (base file, overrides, ``run.epochs``, the forced fields), in its
    JSON form: what a row's configuration is built on besides its own values (NT-093)."""
    return json.loads(json.dumps(base.to_dict(), sort_keys=True, default=str))


def _write_base_record(out_dir: Path, base: Config) -> str:
    """Store the resolved base under its hash (once) and return the hash; each new row names it (``base_hash``)."""
    resolved = _resolved_base(base)
    digest = short_hash(resolved)
    path = out_dir / BASE_RECORD.format(digest)
    if not path.exists():
        path.write_text(json.dumps(resolved, indent=1, sort_keys=True), encoding="utf-8")
    return digest


def _recorded_base(out_dir: Path, digest: str, today: Dict[str, Any]) -> Optional[Config]:
    """The base Config a row trained with, rebuilt from its directory's ``base-<hash>.json``, when it equals ``today``
    (the spec's resolved base) field by field; None when the file is missing, no longer makes a Config, or differs.
    The record is read as a stored record (``Config.from_stored_dict``): a field added since takes its default, and a
    default changed since its old value (``STORED_CONFIG_FILL``), so a changed default makes the bases differ."""
    try:
        data = json.loads((out_dir / BASE_RECORD.format(digest)).read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            return None
        recorded = Config.from_stored_dict(dict(data))
    except (OSError, ValueError, TypeError, InvalidConfigurationError):
        return None
    return recorded if _resolved_base(recorded) == today else None


def _finished_keys(out_dir: Path, spec: Optional["ScreenSpec"] = None) -> set:
    """The keys of the trials the screen directory already holds a result for (a resume skips them, NT-091, NT-093):
    rows of every results file (:func:`_result_paths`, any shard count), except a row the machine blocked (NT-401,
    :func:`_blocked_by_machine`). A row counts as done only when its own configuration is shown to equal a trial's:

    * a row that names the base it trained with (``base_hash``, written since NT-093): its base is rebuilt from the
      directory's ``base-<hash>.json`` (:func:`_recorded_base`), never taken from ``spec``. When it equals ``spec``'s
      resolved base field by field, the row counts under the identity recomputed from its own values
      (:func:`_row_identity`), so a row recorded under an older identity rule is still found; when it differs (the
      epochs, the base file's content, an override, a default changed since), the row is not done and the trial
      runs again;
    * a row written before NT-093 (no ``base_hash``): its record holds the base file's path but not its content, so
      its base cannot be shown; it counts under its recorded ``trial_key`` only, with
      :func:`neural_trade.experiments.scenario.config_identity`'s caveats (a default changed since does not move the
      key; ``_check_recorded_variance_context`` refuses the one such change a record shows).

    Without ``spec`` every row counts under its recorded key."""
    rows = [row for path in _result_paths(out_dir) for row in _read_jsonl(path) if not _blocked_by_machine(row)]
    if spec is None:
        return {row["trial_key"] for row in rows if row.get("trial_key") is not None}
    today = _resolved_base(spec.base())
    bases: Dict[str, Optional[Config]] = {}
    keys: set = set()
    legacy = differs = 0
    for row in rows:
        digest = row.get("base_hash")
        if digest is None:
            if row.get("trial_key") is not None:
                keys.add(row["trial_key"])
                legacy += 1
            continue
        if digest not in bases:
            bases[digest] = _recorded_base(out_dir, str(digest), today)
        recorded = bases[digest]
        if recorded is None:
            differs += 1
            continue
        key = _row_identity(row, recorded)
        if key is not None:
            keys.add(key)
    if differs:
        logger.warning("[screen %s] %d stored rows trained on another base configuration than this spec's (base file, "
                       "overrides, epochs or a default changed): they count as not done and run again (NT-093)",
                       spec.name, differs)
    if legacy:
        logger.info("[screen %s] %d stored rows predate the recorded base (NT-093): they count as done only under "
                    "their recorded trial keys, since their record holds the base file's path, not its content (RUNBOOK, "
                    "screen mode)", spec.name, legacy)
    return keys


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str, allow_nan=False) + "\n")


def _sanitize_nonfinite(obj: Any, path: str = "") -> Tuple[Any, List[str]]:
    """Recursively replace a non-finite float (NaN, +Inf, -Inf) anywhere inside ``obj`` with ``None``
    (JSON ``null``), returning ``(sanitized, dotted_paths_that_were_non_finite)``. An extreme LAMBDA_*
    can drive a health number (or the direction AUC) to NaN/Inf; ``json.dumps(..., allow_nan=False)``
    (:func:`_append_jsonl`, D-012/D-020-adjacent: every JSONL row must stay strictly valid JSON) would
    otherwise raise on that ONE row and leave the trial permanently unrecorded - a resume just re-runs
    and crashes again. Writing ``null`` instead (never a raw NaN/Infinity token, which the standard
    does not allow) keeps the row, and the trial resumable, at the cost of losing that one number."""
    bad: List[str] = []

    def walk(o: Any, p: str) -> Any:
        if isinstance(o, float):
            if not math.isfinite(o):
                bad.append(p or "<root>")
                return None
            return o
        if isinstance(o, dict):
            return {k: walk(v, f"{p}.{k}" if p else str(k)) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [walk(v, f"{p}[{i}]") for i, v in enumerate(o)]
        return o

    return walk(obj, path), bad


def run_trial(trial: Trial, spec: ScreenSpec, cache: Dict[str, Any],
             trainer: Optional[Callable[..., Any]] = None) -> Dict[str, Any]:
    """Train and score one trial; returns the JSONL row (schema_version, trial identity, config
    diff, health, direction AUC, timings, pass/fail with reasons). ``trainer`` (tests only) replaces
    the real light path: ``trainer(cfg, cache, calibrate=...) -> (health, auc, timings)``.

    Any non-finite number anywhere in the row (see :func:`_sanitize_nonfinite`) is written as ``null``
    and forces ``passed: false`` with a reason naming the field(s), regardless of the spec's
    ``rules:`` - a non-finite health number means training itself broke, not a threshold decision.

    A failed pre-training loss-weight calibration (NT-112, ``health["calib_failed"]``, set by
    :func:`_note_calib_failure` from ``training.lambda_calibration.calibrate_loss_weights``'s NT-111
    return value) forces ``passed: false`` the same way, regardless of ``rules:`` - the trial trained
    with restored, uncalibrated lambdas, never the calibrated ones the screen meant to measure, so it
    must not rank or pass alongside an ordinary trial (``experiments.scorer.score_result`` refuses the
    same failure for the engine's own training path).

    The trial's training preflight (NT-338, :func:`_screen_preflight`) goes to the row's ``preflight``. A violation
    under ``PREFLIGHT: block`` stops the trial before training (``PreflightError``): the row is ``passed: false``, its
    reasons are the violations, and it has no health numbers. A violation under ``warn`` trains the trial and fails
    its row with the same reasons. When the machine stopped the census (``preflight.infrastructure_error``), the row
    is written as it is, but a resume does not count it as done and runs the trial again (NT-401,
    :func:`_finished_keys`)."""
    from neural_trade.training.preflight import PreflightError

    t0 = time.perf_counter()
    try:
        if trainer is not None:
            health, auc, timings = trainer(trial.config, cache, calibrate=spec.run.calibrate)
        else:
            health, auc, timings = _run_trial_light(trial.config, cache, calibrate=spec.run.calibrate,
                                                    **_skip_kwargs(spec))
    except PreflightError as exc:
        summary = preflight_summary(exc.record or {"passed": False, "findings": []})
        violations = [f for f in summary["findings"] if f.get("level", "violation") == "violation"]
        reasons = [f"preflight blocked the trial before training: [{f.get('kind')}] {f.get('message')}"
                   for f in violations] or [f"preflight blocked the trial before training: {exc}"]
        row = {"schema_version": SCHEMA_VERSION, "screen": spec.name, "trial_key": trial.key,
               "trial_index": trial.index, "source": trial.source, "config_diff": trial.params,
               "data_end": trial.data_end, "seed": trial.seed, "health": {}, "direction_auc": {}, "timings": {},
               "passed": False, "reasons": reasons, "wall_s": time.perf_counter() - t0,
               "variance_context": bool(trial.config.VARIANCE_CONTEXT), "preflight": summary}
        return _sanitize_nonfinite(row)[0]
    pf_summary = health.pop("preflight", None) if isinstance(health, dict) else None
    notes: List[str] = []
    unjudged: List[str] = []
    passed, reasons = apply_rules(health, spec.rules, notes=notes, unjudged=unjudged)
    if health.get("calib_failed"):
        passed = False
        _err = health.get("calib_error") or {}
        reasons = list(reasons) + [
            f"loss-weight calibration failed (CALIB_MODE={health.get('calib_mode', '?')}): "
            f"{_err.get('type', 'Error')}: {_err.get('message', '?')}"]
    if pf_summary is not None and pf_summary.get("passed") is False:   # PREFLIGHT: warn trained on its violations
        passed = False
        reasons = list(reasons) + [
            f"preflight (PREFLIGHT: {pf_summary.get('mode')}, trained anyway): [{f.get('kind')}] {f.get('message')}"
            for f in pf_summary.get("findings", []) if f.get("level", "violation") == "violation"]
    row = {"schema_version": SCHEMA_VERSION, "screen": spec.name, "trial_key": trial.key,
          "trial_index": trial.index, "source": trial.source, "config_diff": trial.params,
          "data_end": trial.data_end, "seed": trial.seed, "health": health, "direction_auc": auc,
          "timings": timings, "passed": passed, "reasons": reasons, "wall_s": time.perf_counter() - t0,
          # NT-331: whether this trial trained with the variance-context channels (Config default: on, D-073)
          "variance_context": bool(trial.config.VARIANCE_CONTEXT)}
    if pf_summary is not None:
        row["preflight"] = pf_summary
    if notes:   # NT-423: what the rules could not judge (apply_rules)
        row["notes"] = notes
    if unjudged:   # NT-444: the rules that could not judge this trial (ScreenReport counts it apart)
        row["unjudged_rules"] = unjudged
    row, nonfinite_paths = _sanitize_nonfinite(row)
    if nonfinite_paths:
        row["passed"] = False
        row["reasons"] = list(row["reasons"]) + [f"non-finite value(s) written as null: {', '.join(nonfinite_paths)}"]
    return row


def _group_order(trials: Sequence[Trial]) -> List[Trial]:
    """``trials``, stably sorted by :func:`structural_key` (trials of one group become contiguous,
    keeping their original relative order within the group and between groups' first appearances), so
    :func:`run_screen`'s reuse path builds each group's :class:`_TrialGroup` once and never has to hold
    more than one group's model in memory at a time. Trial IDENTITY (``trial.index``, ``trial.key``)
    and the written row are unaffected: only the ORDER trials run in changes, which resumability does
    not depend on (rows are merged by ``trial_key``, not position)."""
    first_seen: Dict[str, int] = {}
    for t in trials:
        first_seen.setdefault(structural_key(t.config), len(first_seen))
    return sorted(trials, key=lambda t: (first_seen[structural_key(t.config)], t.index))


def run_screen(spec: ScreenSpec, *, store="runs", shard: Optional[Tuple[int, int]] = None,
               max_trials: Optional[int] = None,
               trainer: Optional[Callable[..., Any]] = None) -> ScreenReport:
    """Run every not-yet-resumed trial of ``spec`` that belongs to ``shard`` (default: all of them),
    appending one line per trial to this shard's results file (:func:`_shard_result_path`). At most
    ``max_trials`` trials run in this call (the same command resumes the rest).

    When ``trainer`` is given (tests only), every trial runs through it independently: grouping and
    graph reuse are meaningless for a fake, single-call objective. Otherwise, when
    ``spec.run.reuse_graph`` (default true), trials are processed in :func:`_group_order` and each
    contiguous run of one :func:`structural_key` shares one :class:`_TrialGroup`; ``reuse_graph:
    false`` keeps every trial on the original fresh-model-per-trial path (:func:`_run_trial_light`)."""
    trials = [t for t in build_trials(spec) if shard_of(t.index, shard)]
    out_dir = Path(store) / "screens" / spec.name
    variance_context = bool(spec.base().VARIANCE_CONTEXT)
    _check_recorded_variance_context(spec, out_dir, variance_context)     # NT-345: before anything is written
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / f"spec-{spec.spec_hash}.json"
    if not spec_path.exists():
        record = dict(spec.to_dict(), effective={"VARIANCE_CONTEXT": variance_context})
        spec_path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    base_hash = _write_base_record(out_dir, spec.base())   # NT-093: what the new rows trained on
    results_path = _shard_result_path(out_dir, shard)
    done_keys = _finished_keys(out_dir, spec)
    cache: Dict[str, Any] = {}
    report = ScreenReport(spec.name, str(results_path), len(trials))
    use_groups = trainer is None and spec.run.reuse_graph
    ordered = _group_order(trials) if use_groups else trials
    skip_kwargs = _skip_kwargs(spec)   # NT-444: the clip rule's skip, for the reused-graph trainer
    group: Optional[_TrialGroup] = None
    for position, trial in enumerate(ordered, start=1):
        if trial.key in done_keys:
            report.skipped += 1
            continue
        if max_trials is not None and report.ran >= max_trials:
            break
        logger.info("[screen %s] trial %d/%d (%s %s, slice %s, seed %s)", spec.name, position,
                    len(trials), trial.source, trial.params, trial.data_end, trial.seed)
        if use_groups:
            # The clip rule's skip is the spec's (NT-444: updates by default; an explicit
            # rules.clip_skip_epochs that would leave any trial with nothing judged was already refused by
            # _check_min_epochs_per_trial in build_trials), the same as run_trial's own default branch.
            key = structural_key(trial.config)
            if group is None or group.key != key:
                if group is not None:
                    tf.keras.backend.clear_session()
                group = _TrialGroup(trial.config)
            row = run_trial(trial, spec, cache,
                            trainer=lambda cfg, c, *, calibrate, _g=group, _k=skip_kwargs: _g.run_one(
                                cfg, c, calibrate=calibrate, **_k))
        else:
            # trainer=None here (use_groups is False and it can still be an explicit fake): run_trial's
            # own default branch takes the clip rule's skip from spec, identically to the group branch.
            row = run_trial(trial, spec, cache, trainer=trainer)
        row["spec_hash"] = spec.spec_hash   # NT-093: the spec record whose base this row's configuration used
        row["base_hash"] = base_hash        # NT-093: the resolved base it trained on (base-<hash>.json)
        _append_jsonl(results_path, row)
        done_keys.add(trial.key)
        report.count(row)
    if group is not None:
        tf.keras.backend.clear_session()
    logger.log(logging.WARNING if report.noted else logging.INFO, "%s", report.summary_line())
    return report


__all__ = ["CLIP_GROUPS", "CONTINUOUS_FIELDS", "DEFAULT_CLIP_SKIP_UPDATES", "DEFAULT_MAX_MASKED_STEPS",
           "JOINT_NORM_RENAMES", "OUTPUT_DETECTORS", "clip_fields",
           "RESULTS_FILE", "RunOptions", "ScreenError",
          "ScreenReport", "ScreenSpec", "SCHEMA_VERSION", "Trial", "apply_rules", "build_trials",
          "merge_results", "parse_shard", "run_screen", "run_trial", "shard_of", "structural_key"]
