"""The training preflight (NT-325, D-074 "training contract", part 1): the configuration.

Two checks run before the first training step of ``train_and_evaluate``; both write ``preflight.json`` to the
run directory (``docs/RUNBOOK.md`` "Preflight: reading preflight.json").

1. **The effective configuration equals the requested one** (:func:`check_effective`, in the training process,
   microseconds). For every Config field that the model, the losses or the optimizers read, the requested value
   (a snapshot taken when ``train_and_evaluate`` had its final Config) is compared with the value the live
   objects hold after every override, calibration, ablation and clamp. A difference that no declared rule
   explains is a violation, and the finding names the field and the code that wrote the value (the loss weights
   are traced: :func:`_install_lambda_tracing`). Declared rules: the loss-weight calibration pass (a weight it
   rescales stays inside ``[CALIB_LAMBDA_MIN, CALIB_LAMBDA_MAX]`` and must equal the value the pass reports; a
   configured 0 stays 0, except the declared ``CALIB_VOL_ZERO_TO_FLOOR`` lift of LAMBDA_VOL, D-058), and
   ``ABLATE_LAMBDAS``.
2. **Every knob has an effect** (:func:`census`, in a CPU subprocess). A knob is a tunable field (and any field
   declared ``knob=True``, ``core/config.py``). On a fixed, seeded tiny batch each knob is moved (x1.5, the
   next choice, flipped) and five observables are compared with the baseline, cheapest first, until one differs:
   (a) the initial loss terms and the weight signature; (b) the loss terms at the activated state of the hinges
   (NT-338: synthetic price and variance heads that put every hinge of the loss past its threshold, so a knob of a
   term that is 0 at initialisation, such as LAMBDA_VAC, LAMBDA_IFE or RHO_MAX, still shows whether the code reads
   it); (c) the base gradients through the variant's own gradient clip, the code ``train_step`` runs
   (``CustomTrainModel._guard_and_clip``), at a norm above the clip (NT-380: GRAD_CLIP_NORM); (d) the gradient norms;
   (e) the parameter updates of a fixed gradient sequence through the variant's own optimizers (so a learning rate,
   a momentum or a decay shows). A continuous knob that moves none of them is moved further, to its moved value times
   1e3, 1e6 and 1e9 (NT-386: a small weight beside large ones moves no observable by the relative tolerance; a knob
   the code does not read moves nothing at any value). A knob that changes none of them fails unless Config declares
   it inactive in this configuration with a reason (``inactive_when``). Every knob goes through every stage, a
   declared one included (NT-338), so a declaration that any stage contradicts fails as a stale
   declaration. The census runs in a subprocess so that nothing is built in the training process: the real model's
   initial weights, the Keras name counters and the TF op-seed stream are untouched (the golden run is unchanged).
   Its result is cached by a hash of the census-relevant Config values, the declared state of every knob, the code
   of the packages it exercises and the TF version: under the exact values (the configuration's own result), and,
   when it has no finding, also with each continuous knob reduced to its zero or non-zero state, so the
   configurations of a sweep share one clean census (NT-338) while a finding never passes from one configuration to
   another (:func:`run_census`). A census the machine kills (memory: NT-365) is an ``infrastructure_error``, retried
   once and never cached, and the processes that need one key (a screen's shards) compute it once under a lock file
   (NT-381). The census also runs one ``train_step`` and one
   ``test_step`` of its base model (weights restored afterwards) under a recording Config, so the fields it reports
   as used (the rows of check 1) include those only the training step reads.
3. **The mathematics at initialisation** (NT-326, ``training/preflight_maths.py``): two more CPU subprocesses next to
   the knob shards measure, with the loss weights the first training step uses (after the calibration pass and
   ``ABLATE_LAMBDAS``), the loss terms against their expectations, their units, a gradient census and a one-batch
   overfit, judged against ``configs/preflight_thresholds_v4.yaml``; their findings join the census's. The gradient
   share bounds are advisory (NT-326's fallback until the owner decides their design): a share outside its bounds is
   a ``warning`` finding, recorded and logged, never a block. The maths measure the exact values (the loss weights
   they judge, the learning rate of the overfit), so their cache entry is keyed by them, apart from the knob census.
4. **The learning rates against their band** (NT-329, NT-404 point 3, :func:`check_lr_band`, in this process,
   milliseconds): the configured main LR and indicator LR against the band that the frozen file
   ``configs/lr_bands_v2.yaml`` holds for this configuration, by the rule of ``runs/experiments/lr_range_v3/SPEC.md``
   section 5: a warning only when at least n - j + 1 of the n range tests put the band's edge more than 1.5 grid
   steps beyond the configured LR (the order-statistic bound ``L*`` or ``U*`` more than the file's ``margin_steps``
   away). A version-1 file (``configs/lr_bands_v1.yaml``, lr_range_v2's rule) is still read by its own rule. Beyond
   the band is a ``warning``; no band measured (the file missing, as until the measurement's file is committed, or a
   placeholder) is a ``note``. It never blocks.

``PREFLIGHT: block`` (default) raises :class:`PreflightError` before training on a violation; ``warn`` logs it,
and the run records the mode so that the paired comparator refuses a verdict on it. A run that trains nothing (its
weights are loaded) is not checked; its record says where the weights come from and whether the run that trained
them passed its preflight (NT-338, :func:`weights_provenance`), and the comparator refuses it unless they did. A
finding has a level:
``violation`` (blocks under ``block``), ``warning`` (an advisory check that failed: recorded in ``preflight.json``,
counted in ``status.json`` as ``preflight_warnings`` and logged, never blocking) or ``note`` (an observation).
"""
from __future__ import annotations

import argparse
import calendar
import collections
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from neural_trade.core.config import Config

logger = logging.getLogger(__name__)

PREFLIGHT_VERSION = 1
#: seed of the census's batch, model initialisation and stochastic layers
CENSUS_SEED = 20251202
#: set to "skip" to skip the census (the test suite does, tests/conftest.py); recorded in preflight.json, and the
#: comparator refuses a verdict on such a run
CENSUS_ENV = "NT_PREFLIGHT_CENSUS"
CACHE_ENV = "NT_PREFLIGHT_CACHE"
#: the census's synthetic data: windows, price level, and the target scale / mean (dollars per sigma)
_N_WINDOWS = 128
PRICE, PRED_SCALE, PRED_MEAN = 40000.0, 100.0, 0.3
_FIT_BATCH = 16   # small, so a long window (LOOKBACK 240+) of the full indicator catalogue fits in memory
#: observables are equal within this relative tolerance (plus ABS_TOL); the float noise of a rebuilt model is about 1e-4
REL_TOL = 1e-3
ABS_TOL = 1e-9
#: the fixed gradient multipliers of the optimizer observable (step 1 of Adam ignores its betas: its update is
#: lr * sign(g); a second and third step with other gradients show them)
_OPT_SEQUENCE = (1.0, -0.5, 2.0)
#: the activated state of the hinges (NT-338, :meth:`_Census._activated_heads`), in the scaled units of the heads:
#: price heads of alternating sign across the horizons, ACTIVATED_AMPLITUDE x max(1, LAMBDA_VAC) to twice that over the
#: batch, |price| falling with the horizon; variance heads of 0.8 to 1.2 x ACTIVATED_VARIANCE (below Casimir's v_ref 1)
ACTIVATED_AMPLITUDE = 3.0
ACTIVATED_VARIANCE = 0.25
#: the census's unsigned labels (NT-320, only with Config.UNSIGNED_TARGETS): each event happens with probability
#: UNSIGNED_RATE on every window and horizon, and a share UNSIGNED_MASKED of the labels is masked (NaN, a label that
#: cannot be computed), drawn from a stream of their own (the census seed plus UNSIGNED_SEED_OFFSET), so every other
#: draw of the census is the same with the head on or off
UNSIGNED_RATE, UNSIGNED_MASKED, UNSIGNED_SEED_OFFSET = 0.3, 1.0 / 16.0, 320
#: the gradient-clip stage (NT-380, :meth:`_Census._clip_obs`): each optimizer group's base gradients are scaled to the
#: global norm CLIP_AMPLITUDE x max(1, the base GRAD_CLIP_NORM), above the base clip and above its moved value (x1.5,
#: or 1.0 from 0), so that the clip acts in the base and in the variant whatever the census batch's own gradient norm
CLIP_AMPLITUDE = 4.0
#: NT-386: the further moves of a continuous knob whose ordinary move changed no observable, as factors of the
#: ordinary move's value, tried in turn, then one absolute move to the field's class default, or 1.0 when that is 0
#: (:func:`_escalated_moves`)
ESCALATION_FACTORS = (1e3, 1e6, 1e9)
#: packages of neural_trade whose code the census exercises (the cache key hashes their sources)
_CODE_PACKAGES = ("core", "models", "losses", "training", "indicators", "registries", "utils", "metrics", "data")
#: single modules outside those packages whose code the census runs (NT-320: the unsigned head's logistic fit)
_CODE_FILES = ("evaluation/unsigned.py",)


class PreflightError(RuntimeError):
    """A preflight violation under ``PREFLIGHT: block``. The message lists every finding; ``record`` is the
    preflight record :func:`gate` wrote (None when raised elsewhere), so a caller without a run directory (the
    screen, NT-338) can still keep it."""

    def __init__(self, message: str, record: Optional[Mapping[str, Any]] = None):
        super().__init__(message)
        self.record = record


@dataclass
class Finding:
    """One violation; with ``level='warning'`` a failed advisory check (recorded and logged, it does not block: the
    gradient share bounds, NT-326), with ``level='note'`` an observation that does not block."""
    kind: str                  # effective_config | no_effect | stale_declaration | census_error | note | ...
    field: str
    message: str
    level: str = "violation"   # violation | warning | note
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "field": self.field, "level": self.level, "message": self.message,
                **({"detail": self.detail} if self.detail else {})}


# ------------------------------------------------------------------------------------ the machine, not the config
#: NT-365: the finding kind of a census that could not run because the machine ran out of a resource (memory: the
#: Windows commit limit, docs/RUNBOOK.md "Traps on this machine"). It says nothing about the configuration: it is
#: retried once, never cached, and a persistent one stops the run with a message that names the machine.
INFRA_KIND = "infrastructure_error"
#: exit codes of a census subprocess killed by the machine: 0xC0000005 (access violation) and 0xC00000FD (stack
#: overflow), seen when the commit limit is hit; the signed forms are what a 32-bit view of the code gives
INFRA_EXIT_CODES = frozenset({3221225477, 3221225725, -1073741819, -1073741571})
#: text of an error the machine causes, in a subprocess's stderr or an exception's type and message
INFRA_MARKERS = ("DLL load failed", "paging file is too small", "paging file too small", "Файл подкачки слишком мал",
                 "ResourceExhaustedError", "_ArrayMemoryError", "MemoryError", "OOM when allocating")
#: seconds before the one retry of a census subprocess that failed for the machine (NT_PREFLIGHT_RETRY_WAIT)
RETRY_WAIT_ENV = "NT_PREFLIGHT_RETRY_WAIT"
RETRY_WAIT_S = 20.0
#: the knob-census shards asked for by hand (otherwise a quarter of the logical CPUs, at most 5: :func:`_workers`)
WORKERS_ENV = "NT_PREFLIGHT_WORKERS"
#: NT-440: how many preflight subprocesses run side by side also respects the free commit charge
#: (:func:`side_by_side_plan`): each counts at its peak private commit in GiB, measured one at a time on the reference
#: config and rounded up to 0.1 GiB (``runs/impl_logs/nt-380/sizes.log``; a larger network takes more), and
#: COMMIT_RESERVE_GB stays free (NT_PREFLIGHT_COMMIT_RESERVE_GB)
COMMIT_RESERVE_ENV = "NT_PREFLIGHT_COMMIT_RESERVE_GB"
COMMIT_RESERVE_GB = 8.0
#: the mathematics' two subprocesses (NT-326), by the parts they measure
MATHS_COMMIT_GB = {"terms units gradient": 4.1, "overfit": 2.4}
#: one knob-census shard, by the number of shards the knobs are split over (the base model it builds is most of it: a
#: shard of all 40 knobs took 2.22 GiB, one of 7 knobs 2.18)
CENSUS_SHARD_COMMIT_GB = {1: 2.3, 2: 2.2, 5: 2.2}


def is_infrastructure_failure(returncode: Optional[int] = None, text: str = "") -> bool:
    """True when a census subprocess's exit code or its output (or an exception's ``type: message``) says the machine
    failed it, not the configuration (NT-365): a DLL load failure (Windows' "paging file too small" at import), an
    exit code 3221225477 or 3221225725, or ``ResourceExhaustedError`` / ``_ArrayMemoryError`` / ``MemoryError``."""
    if returncode is not None and int(returncode) in INFRA_EXIT_CODES:
        return True
    text = text or ""
    return any(marker in text for marker in INFRA_MARKERS)


def is_infrastructure_exception(exc: BaseException) -> bool:
    """:func:`is_infrastructure_failure` for an exception raised in this process (a knob's observation): a
    ``MemoryError`` (numpy's ``_ArrayMemoryError`` included), TensorFlow's ``ResourceExhaustedError``, or a message that
    names the machine."""
    if isinstance(exc, MemoryError):
        return True
    names = " ".join(c.__name__ for c in type(exc).__mro__)
    return is_infrastructure_failure(None, f"{names}: {exc}")


def stopped_by_machine(record: Optional[Mapping[str, Any]]) -> bool:
    """True when a preflight record (``preflight.json``, a ``PreflightError``'s ``record``, or a screen row's
    ``preflight`` summary) says a census subprocess failed for the machine on its attempt and its retry
    (``infrastructure_error``, NT-365). The checks did not all run, so the run's outcome is not a result about the
    configuration: the stability harness does not count it as a verdict (NT-400) and a screen resume runs the trial
    again (NT-401). It is True also when a real finding stands beside the machine's failure (NT-399): that finding
    blocks the run, but the census that would say whether there are more is incomplete."""
    return bool(record) and bool(record.get("infrastructure_error"))


def _retry_wait() -> float:
    try:
        return max(0.0, float(os.environ[RETRY_WAIT_ENV]))
    except (KeyError, ValueError):
        return RETRY_WAIT_S


def servable(entry: Optional[Mapping[str, Any]]) -> bool:
    """Whether a cache entry may be served (NT-381): never one that holds a ``census_error`` or an
    ``infrastructure_error`` finding, so a census that failed (for the machine, or an exception a later code fixes) is
    computed again instead of blocking its configuration for the cache's 30 days. Entries cached before NT-365 that
    hold a memory failure as a ``census_error`` are refused by the same rule."""
    if entry is None:
        return False
    return not any(f.get("kind") in ("census_error", INFRA_KIND) for f in entry.get("findings") or [])


# ------------------------------------------------------------------------------------ write tracing
#: (id(model), loss-weight key, value, "file:line in function") of the most recent writes of the loss weights
_LAMBDA_WRITES: "collections.deque" = collections.deque(maxlen=20000)


def _caller(depth: int) -> str:
    """``file:line (function)`` of the nearest frame above ``depth`` that is not library code (Keras routes an
    attribute assignment through its own ``__setattr__``)."""
    try:
        f = sys._getframe(depth)
        while f.f_back is not None and "site-packages" in Path(f.f_code.co_filename).as_posix():
            f = f.f_back
        return f"{Path(f.f_code.co_filename).as_posix().split('neural_trade/')[-1]}:{f.f_lineno} ({f.f_code.co_name})"
    except ValueError:  # pragma: no cover
        return "unknown"


def _install_lambda_tracing() -> None:
    """Wrap the setter of every loss-weight property of ``CustomTrainModel`` so that the last writer of each
    weight is known (a ``file:line (function)`` string). Idempotent; one function call per assignment, never in
    the training step (assignments happen in the constructor, the calibration pass, schedules and ablations)."""
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.training.lambdas import _LAMBDA_VARIABLE_KEYS

    for key in _LAMBDA_VARIABLE_KEYS:
        prop = CustomTrainModel.__dict__.get(f"lambda_{key}")
        if prop is None or getattr(prop.fset, "_nt_traced", False):
            continue

        def _set(self, value, _orig=prop.fset, _key=key):
            _LAMBDA_WRITES.append((id(self), _key, float(value), _caller(2)))
            _orig(self, value)

        _set._nt_traced = True
        setattr(CustomTrainModel, f"lambda_{key}", property(prop.fget, _set, doc=prop.__doc__))
    clip = CustomTrainModel.__dict__.get("grad_clip_norm")
    if clip is not None and not getattr(clip.fset, "_nt_traced", False):
        def _set_clip(self, value, _orig=clip.fset):
            _LAMBDA_WRITES.append((id(self), "grad_clip_norm", float(value), _caller(2)))
            _orig(self, value)

        _set_clip._nt_traced = True
        CustomTrainModel.grad_clip_norm = property(clip.fget, _set_clip, doc=clip.__doc__)


#: (id(config), field, value, "file:line in function") of writes to a watched Config after its snapshot
_CFG_WRITES: "collections.deque" = collections.deque(maxlen=20000)
_WATCHED_CFGS: set = set()


def _install_cfg_tracing() -> None:
    """Make ``Config.__setattr__`` record who writes a watched Config (idempotent; a set lookup per assignment)."""
    if getattr(Config.__setattr__, "_nt_traced", False):
        return
    plain = Config.__setattr__

    def traced(self, name, value):
        if id(self) in _WATCHED_CFGS:
            _CFG_WRITES.append((id(self), name, value, _caller(2)))
        plain(self, name, value)

    traced._nt_traced = True
    Config.__setattr__ = traced


def last_cfg_writer(cfg: Config, name: str) -> Optional[str]:
    """``file:line (function)`` of the last traced write of ``cfg.<name>`` after its snapshot, if any."""
    for cid, field_name, _v, where in reversed(_CFG_WRITES):
        if cid == id(cfg) and field_name == name:
            return where
    return None


def last_writer(model, key: str, value: Optional[float] = None) -> Optional[str]:
    """``file:line (function)`` of the last traced write of ``model``'s loss weight ``key`` (or ``grad_clip_norm``).

    With ``value`` (the live value) the writer is named only when the value it wrote equals the live one. A later
    write that bypassed the traced setter (``model._lambda_vars[key].assign(...)``, or ``model.lambda_<key>.assign``,
    since the property's getter returns the ``tf.Variable``) leaves the last traced write holding another value;
    naming it would blame code that wrote the right value, so None is returned."""
    for mid, k, v, where in reversed(_LAMBDA_WRITES):
        if mid == id(model) and k == key:
            if value is not None and not _close(float(v), float(value), 1e-6):
                return None
            return where
    return None


def _untraced(holder: str) -> str:
    """The finding's text when no traced write holds the live value."""
    return (f"no traced write of the current value (held by {holder}; it was written without the traced "
            f"setter, for example by a direct .assign() on the variable)")


def _lambda_holder(key: str) -> str:
    return f"the model's _lambda_vars[{key!r}] (CustomTrainModel.lambda_{key}, training/lambdas.py)"


def _num_or_none(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _writer_text(model, key: str, value) -> str:
    return last_writer(model, key, _num_or_none(value)) or _untraced(_lambda_holder(key))


def _changed_by(model, key: str, value) -> Dict[str, Any]:
    """The row's ``changed_by`` (the traced writer of the live value, or None) and, without one, its ``holder``
    (NT-338: what holds the value, in the row's detail and not only in the finding's message)."""
    where = last_writer(model, key, _num_or_none(value))
    return {"changed_by": where} if where else {"changed_by": None, "holder": _lambda_holder(key)}


# ------------------------------------------------------------------------------------ effective config
#: the loss weights the calibration pass rescales (training/lambda_calibration.py ``_CALIB_LAMBDA_NAMES``), and the
#: three outer multipliers it rescales when CALIB_OUTER is on
_CALIBRATED = ("LAMBDA_SHORT", "LAMBDA_POINT", "LAMBDA_LONG", "LAMBDA_EXTENDED_TREND", "LAMBDA_DIR", "LAMBDA_VAR",
               "LAMBDA_VOL", "LAMBDA_CRPS", "LAMBDA_SOFT_ECE", "LAMBDA_T_PERP", "LAMBDA_CASIMIR", "LAMBDA_HD",
               "LAMBDA_IFE", "LAMBDA_UNSIGNED")   # LAMBDA_UNSIGNED: rescaled to the reference, not in it (NT-320)
_CALIBRATED_OUTER = ("LAMBDA_TREND_OUTER", "LAMBDA_DIR_OUTER", "LAMBDA_NLL_OUTER")


def requested_of(cfg: Config) -> Dict[str, Any]:
    """The requested configuration: a deep copy of every field, taken when ``train_and_evaluate`` has its final
    Config and before it builds anything. Also arms the write tracing of the loss weights and of this Config."""
    _install_lambda_tracing()
    _install_cfg_tracing()
    _WATCHED_CFGS.add(id(cfg))
    return cfg.to_dict()


def _close(a: float, b: float, rel: float = 1e-6) -> bool:
    if a != a and b != b:   # both NaN: a non-finite weight the calibration pass itself reports; the StabilityGuard
        return True         # (NT-038) stops such a run on its first step with UnstableTrainingError
    return abs(a - b) <= rel * max(abs(a), abs(b)) + 1e-12


def _lr_of(opt) -> Optional[float]:
    import tensorflow as tf
    try:
        return float(tf.keras.backend.get_value(opt.learning_rate))
    except Exception:
        return None


#: registry key of a built-in optimizer -> class name of what its builder returns (registries/optimizers.py)
_OPT_CLASS = {"adam": "Adam", "adamw": "AdamW", "sgd_momentum": "SGD", "rmsprop": "RMSprop", "nadam": "Nadam"}
_LIVE_NAME = {v: k for k, v in _OPT_CLASS.items()}
_ADAM_FAMILY = ("adam", "adamw", "nadam")


def _sides(ctx):
    """``(label, optimizer, requested registry key)`` of the main and the indicator optimizer."""
    req = ctx["requested"]
    return [("main", ctx["optimizers"].main, str(req.get("OPTIMIZER_NAME", "adam")).lower()),
            ("indicator", ctx["optimizers"].indicator, str(req.get("INDICATOR_OPTIMIZER_NAME", "adam")).lower())]


def _opt_value(opt, attr):
    import tensorflow as tf
    v = getattr(opt, attr)
    if isinstance(v, (bool, int, float)):
        return v
    return float(tf.keras.backend.get_value(v))


def _optimizer_reader(attr: str, names: Sequence[str]) -> Callable:
    """``[(label, value)]`` of ``attr`` on every optimizer (main, indicator) whose requested key is one of ``names``
    and whose class is the one that key builds (a wrong class is reported by the OPTIMIZER_NAME readers)."""
    def read(ctx):
        out = []
        for label, opt, name in _sides(ctx):
            if name not in names or type(opt).__name__ != _OPT_CLASS[name]:
                continue
            try:
                out.append((label, _opt_value(opt, attr)))
            except AttributeError:
                out.append((label, f"missing on {type(opt).__name__}"))
        return out or None
    return read


def _class_reader(index: int) -> Callable:
    def read(ctx):
        label, opt, name = _sides(ctx)[index]
        if name not in _OPT_CLASS:      # a plugin optimizer: its key has no known class
            return None
        return [(label, _LIVE_NAME.get(type(opt).__name__, type(opt).__name__))]
    return read


#: Config fields whose live counterpart is an optimizer: a difference names the builder (training/optim.py)
_OPTIMIZER_FIELDS = ("OPTIMIZER_NAME", "INDICATOR_OPTIMIZER_NAME", "LR", "INDICATOR_LR_MULT", "ADAM_BETA1", "ADAM_BETA2",
                     "ADAM_EPSILON", "SGD_MOMENTUM", "SGD_NESTEROV", "WEIGHT_DECAY")


def _readers() -> Dict[str, Callable]:
    """Config field -> function(ctx) returning the value the live objects hold: a number, or a list of
    ``(label, value)`` pairs (one per optimizer that holds it), or None when it is not applicable here."""
    from neural_trade.training.lambdas import CONFIG_NAME_OF_KEY

    readers: Dict[str, Callable] = {}
    for key, name in CONFIG_NAME_OF_KEY.items():
        readers[name] = lambda ctx, _k=key: float(getattr(ctx["model"], f"lambda_{_k}"))
    # NT-320: the unsigned head's weight exists only on a model with the head (Config.UNSIGNED_TARGETS)
    readers["LAMBDA_UNSIGNED"] = lambda ctx: (float(ctx["model"].lambda_unsigned)
                                              if getattr(ctx["model"], "_unsigned", None) is not None else None)
    readers["LAMBDA_DIR_ALIGN_OUTER"] = lambda ctx: float(ctx["model"].lambda_dir_align_outer)
    readers["LAMBDA_VAC"] = lambda ctx: float(ctx["model"].config.LAMBDA_VAC)
    readers["OPTIMIZER_NAME"] = _class_reader(0)
    readers["INDICATOR_OPTIMIZER_NAME"] = _class_reader(1)

    def main_lr(ctx):
        lr = _lr_of(ctx["optimizers"].main)
        return None if lr is None else [("main", lr)]
    readers["LR"] = main_lr

    def indicator_mult(ctx):
        lr, ind = ctx["requested"].get("LR"), _lr_of(ctx["optimizers"].indicator)
        return None if not lr or ind is None else [("indicator", ind / float(lr))]
    readers["INDICATOR_LR_MULT"] = indicator_mult
    readers["GRAD_CLIP_NORM"] = lambda ctx: float(ctx["model"].grad_clip_norm.numpy())
    readers["HUBER_DELTA"] = lambda ctx: float(ctx["model"].huber_delta)
    readers["ADAM_BETA1"] = _optimizer_reader("beta_1", _ADAM_FAMILY)
    readers["ADAM_BETA2"] = _optimizer_reader("beta_2", _ADAM_FAMILY)
    readers["ADAM_EPSILON"] = _optimizer_reader("epsilon", _ADAM_FAMILY)
    readers["SGD_MOMENTUM"] = _optimizer_reader("momentum", ("sgd_momentum",))
    readers["SGD_NESTEROV"] = _optimizer_reader("nesterov", ("sgd_momentum",))
    readers["WEIGHT_DECAY"] = _optimizer_reader("weight_decay", ("adamw",))

    def patience(ctx):
        import tensorflow as tf
        plateau = [c for c in ctx.get("callbacks") or [] if isinstance(c, tf.keras.callbacks.ReduceLROnPlateau)]
        return float(plateau[0].patience) if plateau else None
    readers["PATIENCE"] = patience
    return readers


#: where a live value that is neither a loss weight nor an optimizer setting lives (for the finding's text)
_HOLDERS = {"GRAD_CLIP_NORM": "CustomTrainModel._grad_clip_norm_var (training/custom_model.py)",
            "HUBER_DELTA": "CustomTrainModel.huber_delta (training/custom_model.py)",
            "LAMBDA_VAC": "the model's Config (CustomTrainModel.config.LAMBDA_VAC)",
            "LAMBDA_DIR_ALIGN_OUTER": "CustomTrainModel.lambda_dir_align_outer (training/custom_model.py)",
            "PATIENCE": "the ReduceLROnPlateau callback (training/callbacks.py)"}


def _builder_of(registry_key: str) -> str:
    """``file:line (function)`` of the Optimizers-registry builder of ``registry_key``, and who calls it."""
    try:
        import inspect
        from neural_trade.registries.optimizers import Optimizers
        fn = Optimizers.registry[registry_key]
        fn = getattr(fn, "component", fn)
        path = Path(inspect.getsourcefile(fn)).as_posix().split("neural_trade/")[-1]
        return f"{path}:{inspect.getsourcelines(fn)[1]} ({fn.__name__}), called from training/optim.py (build_optimizers)"
    except Exception:
        return f"the Optimizers registry builder of {registry_key!r} (training/optim.py build_optimizers)"


def _same(effective, expected) -> bool:
    if isinstance(expected, str) or isinstance(effective, str):
        return str(effective).lower() == str(expected).lower()
    if isinstance(expected, bool) or isinstance(effective, bool):
        return bool(effective) == bool(expected)
    return _close(float(effective), float(expected), 1e-5)


def check_effective(requested: Mapping[str, Any], cfg: Config, model, optimizers, *, callbacks=None,
                    calib_lambdas: Optional[Mapping[str, Any]] = None, calibrated: bool = False,
                    used_fields: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Compare the requested configuration with what the live objects hold.

    Returns ``{"fields": {name: {...}}, "findings": [Finding, ...]}``: one row per used field (``used_fields``, the
    fields the census saw the model, the losses and the optimizers read; every non-path field when it is not
    known), with the requested and the effective value and where the effective one came from (``live``: a reader
    of the live object; ``config``: the Config at gate time). ``calibrated`` says the loss-weight calibration pass
    ran; ``calib_lambdas`` is what it returned (``training.lambda_calibration``)."""
    ctx = {"model": model, "optimizers": optimizers, "callbacks": callbacks, "requested": requested}
    fields_out: Dict[str, Dict[str, Any]] = {}
    findings: List[Finding] = []
    ablated = set(requested.get("ABLATE_LAMBDAS") or [])
    report = dict(calib_lambdas or {})
    calib_failed = bool(report.get("calib_failed"))
    lam_min = float(requested.get("CALIB_LAMBDA_MIN", 0.1))
    lam_max = float(requested.get("CALIB_LAMBDA_MAX", 20.0))
    vol_floor = bool(requested.get("CALIB_VOL_ZERO_TO_FLOOR", True))
    from neural_trade.training.lambdas import KEY_OF_CONFIG_NAME

    # 1. the live objects against the request, field by field
    for name, read in _readers().items():
        if name not in requested:
            continue
        try:
            raw = read(ctx)
        except Exception as exc:  # a reader that cannot read is itself a finding
            findings.append(Finding("effective_config", name, f"{name}: the live value could not be read ({exc!r})"))
            continue
        if raw is None:
            continue
        pairs = list(raw) if isinstance(raw, list) else [("", raw)]
        want = requested[name]
        key = KEY_OF_CONFIG_NAME.get(name)
        expected, rule, by_calibration = want, None, False
        if name in ablated:
            expected, rule = 0.0, "ablation (ABLATE_LAMBDAS)"
        elif key is not None and calibrated and not calib_failed and f"lambda_{key}" in report:
            expected, rule, by_calibration = float(report[f"lambda_{key}"]), "the calibration pass's own report", True
        bad = [(label, eff) for label, eff in pairs if not _same(eff, expected)]
        effective = pairs[0][1] if len({str(e) for _, e in pairs}) == 1 else {label: e for label, e in pairs}
        entry = {"requested": want, "effective": effective, "source": "live"}
        if bad:
            label, eff = bad[0]
            holder = None   # NT-338: without a traced writer, the row's detail names what holds the live value
            if name in _OPTIMIZER_FIELDS:
                where = _builder_of(requested.get("INDICATOR_OPTIMIZER_NAME" if label == "indicator" else
                                                  "OPTIMIZER_NAME", "adam"))
                where_text = f"; built by {where}; optimizer writes are not traced"
            elif key is not None:
                where = last_writer(model, key, _num_or_none(eff))
                holder = None if where else _lambda_holder(key)
                where_text = (f"; the last write of this weight is {where}" if where else
                              "; " + _untraced(_lambda_holder(key)))
            else:
                where = (last_writer(model, "grad_clip_norm", _num_or_none(eff)) if name == "GRAD_CLIP_NORM"
                         else None) or last_cfg_writer(cfg, name)
                holder = None if where else _HOLDERS.get(name, "the live object")
                where_text = (f"; the last write is {where}" if where else
                              f"; no traced write (held by {holder}, set from the Config when it was built; "
                              f"something wrote it without the traced setter)")
            msg = (f"{name}: requested {want!r}, effective {eff!r}" + (f" on the {label} optimizer" if label else "")
                   + (f", expected {expected!r} ({rule})" if rule else "") + "; no declared rule explains it" + where_text)
            entry.update(status="violation", expected=expected, changed_by=where, **({"holder": holder} if holder else {}))
            findings.append(Finding("effective_config", name, msg, detail=entry.copy()))
        elif by_calibration and effective != effective:
            entry.update(status="explained", rule="a non-finite weight the calibration pass reports; the "
                         "StabilityGuard (NT-038) stops the run on its first step")
        elif by_calibration and not _close(float(effective), float(want), 1e-5):
            # the calibration pass moved it: its change must itself follow the declared rule
            lifted = (want == 0 and name == "LAMBDA_VOL" and vol_floor)
            if want == 0 and not lifted:
                entry.update(status="violation", expected=want, **_changed_by(model, key, effective))
                findings.append(Finding(
                    "effective_config", name, f"{name}: configured 0 came out {effective:.6g}, and no declared "
                    f"rule lifts it (CALIB_VOL_ZERO_TO_FLOOR covers LAMBDA_VOL only; D-058); "
                    f"last write {_writer_text(model, key, effective)}", detail=entry.copy()))
            elif want != 0 and not (lam_min * (1 - 1e-5) <= effective <= lam_max * (1 + 1e-5)):
                entry.update(status="violation", expected=want, **_changed_by(model, key, effective))
                findings.append(Finding(
                    "effective_config", name, f"{name}: requested {want:.6g}, calibrated to {effective:.6g}, "
                    f"outside the declared clamp [{lam_min:g}, {lam_max:g}]; last write "
                    f"{_writer_text(model, key, effective)}",
                    detail=entry.copy()))
            else:
                entry.update(status="explained", rule=("lift of a configured 0 to the floor "
                                                       "(CALIB_VOL_ZERO_TO_FLOOR, D-058, NT-118)" if lifted else
                                                       f"calibration rescale inside [{lam_min:g}, {lam_max:g}]"))
                at_clamp = (_close(effective, lam_min, 1e-4) or _close(effective, lam_max, 1e-4)) and not lifted
                if at_clamp:
                    entry["at_clamp"] = True
                    findings.append(Finding(
                        "note", name, f"{name}: requested {want:.6g}, calibrated to the clamp bound "
                        f"{effective:.6g} (the clamp bound the weight)", level="note"))
        else:
            entry.update(status="equal" if rule is None else "explained", **({"rule": rule} if rule else {}))
        fields_out[name] = entry

    # 2. every other used field: the Config at gate time against the snapshot (the model reads its Config object)
    now = cfg.to_dict()
    model_cfg = model.config.to_dict() if getattr(model, "config", cfg) is not cfg else now
    flagged = {f.field for f in findings}
    if used_fields is None:
        used = {n for n in requested if Config.field_specs()[n].group != "paths" and n not in _NO_KEY}
    else:
        used = set(used_fields)
    for name, was in requested.items():
        if name in flagged:
            continue
        for source, values in (("the Config", now), ("the model's Config", model_cfg)):
            if values.get(name) != was and name not in ablated:
                where = last_cfg_writer(cfg, name)
                row = {"requested": was, "effective": values.get(name), "source": "config", "status": "violation",
                       "changed_by": where, **({} if where else {"holder": source})}
                findings.append(Finding(
                    "effective_config", name, f"{name}: requested {was!r}, {source} now holds {values.get(name)!r}; "
                    f"no declared rule explains it (written after train_and_evaluate took its snapshot"
                    + (f"; the last write is {where})" if where else f"; no traced write: held by {source})"),
                    detail={k: v for k, v in row.items() if k != "source"}))
                fields_out[name] = row
                break
        else:
            if name in used and name not in fields_out:
                fields_out[name] = {"requested": was, "effective": now.get(name), "source": "config",
                                    "status": "explained" if name in ablated else "equal"}
    return {"fields": fields_out, "findings": findings, "checked_fields": len(fields_out),
            "live_fields": sum(1 for e in fields_out.values() if e["source"] == "live")}


# ------------------------------------------------------------------------------------ the census
def _move(spec, cfg: Config):
    """A new valid value for ``spec`` (x1.5, x0.5 as the alternative, the next choice, flipped), or None."""
    value = getattr(cfg, spec.name)
    cands: List[Any] = []
    if isinstance(value, bool):
        cands = [not value]
    elif spec.choices:
        names = list(spec.choices)
        i = names.index(value) if value in names else -1
        cands = [names[(i + k) % len(names)] for k in range(1, len(names))]
    elif isinstance(value, int):
        cands = [max(int(round(value * 1.5)), value + 1), max(int(value / 2), 1), value + 2]
    elif isinstance(value, float):
        cands = [value * 1.5, value * 0.5] if value != 0 else [1.0, 0.5, 0.1]
    for new in cands:
        if new == value:
            continue
        try:
            cfg.copy(**{spec.name: new})
        except Exception:
            continue
        return new
    return None


def _escalated_moves(spec, cfg: Config, moved_to) -> List[float]:
    """NT-386: the further moves of a continuous knob (a float without choices) whose ordinary move ``moved_to``
    changed no observable, in the order the census tries them, each a value ``cfg`` accepts:

    1. ``moved_to`` times each of :data:`ESCALATION_FACTORS` (an upper bound of the field, ``le``, ends them). A knob's
       effect counts only above the relative tolerance (``REL_TOL``) of an observable, so a weight that is small beside
       the others shows none at x1.5: LAMBDA_VAR at 1e-6 on the reference config moves the total by about 4e-7 of it
       and the gradients by less than the tolerance (``runs/impl_logs/nt-338/tiny_weights.log``). Moved further, its
       term reaches the tolerance.
    2. Then one absolute move: to the field's class default, or to 1.0 when that is 0 or None. A weight smaller still
       moves no observable even at 1e9 times its move (below about 6e-16 on the reference config, qa-deep of NT-386;
       5e-324 is 0 in float32), and Config accepts it, so the relative moves alone leave a false ``no_effect``. It is
       left out when it is the configured value, the ordinary move or a value already listed.

    A knob the code does not read moves nothing at any value, so a further move adds no false effect; the tolerance is
    unchanged."""
    if spec.choices is not None or spec.type != "float" or isinstance(moved_to, bool) \
            or not isinstance(moved_to, (int, float)):
        return []
    out: List[float] = []
    if moved_to != 0:
        for factor in ESCALATION_FACTORS:
            value = float(moved_to) * factor
            try:
                cfg.copy(**{spec.name: value})
            except Exception:
                break
            out.append(value)
    default = Config.field_specs()[spec.name].default
    target = 1.0 if default is None or isinstance(default, bool) or not isinstance(default, (int, float)) \
        or default == 0 else float(default)
    current = getattr(cfg, spec.name)
    if target not in out and target != moved_to and target != current:
        try:
            cfg.copy(**{spec.name: target})
        except Exception:
            return out
        out.append(target)
    return out


@dataclass
class _Observation:
    values: Dict[str, float]


def _flat_floats(prefix: str, obj) -> Dict[str, float]:
    import numpy as np
    out: Dict[str, float] = {}
    names = getattr(obj, "_fields", None)
    items = zip(names, obj) if names else enumerate(obj)
    for k, v in items:
        try:
            arr = np.asarray(v, dtype="float64")
        except (TypeError, ValueError):
            continue
        if arr.size == 1:
            out[f"{prefix}{k}"] = float(arr.reshape(()))
    return out


def _differs(a: float, b: float) -> bool:
    """Whether two values of one observable differ beyond the census's tolerance. NT-386: a finite value that turns
    non-finite (inf or NaN), or the reverse, differs: the knob is read (a knob nothing reads changes nothing, so it
    cannot pass by this). Two NaN do not differ, nor two equal infinities."""
    finite_a, finite_b = math.isfinite(a), math.isfinite(b)
    if finite_a and finite_b:
        return abs(a - b) > REL_TOL * max(abs(a), abs(b)) + ABS_TOL
    if finite_a != finite_b:
        return True
    if a != a and b != b:  # both NaN
        return False
    return a != b           # +inf against -inf, or NaN against an infinity


def _first_difference(base: Mapping[str, float], var: Mapping[str, float]) -> Optional[Dict[str, Any]]:
    """The observable that changed most (relative; a change to or from a non-finite value counts as the largest), or
    None when every shared observable is equal."""
    best, best_rel = None, 0.0
    for k in sorted(set(base) | set(var)):
        a, b = base.get(k), var.get(k)
        if a is None or b is None:
            return {"observable": k, "base": a, "variant": b}
        if _differs(a, b):
            rel = (abs(a - b) / (max(abs(a), abs(b)) + ABS_TOL) if math.isfinite(a) and math.isfinite(b)
                   else math.inf)
            if best is None or rel > best_rel:
                best, best_rel = {"observable": k, "base": a, "variant": b}, rel
    return best


def _recording(cfg: Config, reads: set) -> Config:
    """A copy of ``cfg`` whose class records every field read into ``reads`` (set ``obj.__class__ = type(cfg)``
    to stop recording)."""
    obj = cfg.copy()
    names = set(Config.field_names())

    class _Recording(type(obj)):
        def __getattribute__(self, name):
            if name in names:
                reads.add(name)
            return super().__getattribute__(name)

    obj.__class__ = _Recording
    return obj


def census_batch(data: Mapping[str, Any], n: Optional[int] = None) -> tuple:
    """The census batch as a dataset batch: ``(x, y, last_close, ext)``, and the unsigned labels as a fifth element when
    the census has them (NT-320); the first ``n`` windows when ``n`` is given."""
    keys = ("x", "y", "last_close", "ext") + (("unsigned",) if "unsigned" in data else ())
    return tuple(data[k] if n is None else data[k][:n] for k in keys)


def split_unsigned(model, pred, data: Mapping[str, Any]) -> Tuple[List[Any], Any]:
    """``(the 3N + 1 predictive outputs, custom_loss's unsigned= argument)`` of a census forward ``pred`` of ``model``
    (a ``CustomTrainModel``): with the unsigned head (NT-320) its logits are split off by name, paired with the census's
    labels ``data["unsigned"]`` (the first windows, as many as ``pred`` has rows); ``(pred, None)`` without it."""
    state = getattr(model, "_unsigned", None)
    if state is None:
        return list(pred), None
    labels = data.get("unsigned")
    if labels is not None:
        labels = labels[:int(pred[0].shape[0])]
    return state.split(pred, labels)


class _Census:
    """One census: the baseline observed once, then every knob's variant, cheapest observable first."""

    def __init__(self, cfg: Config, batch: int = 12, *, step: bool = True, price_mult: float = 1.0,
                 seed: Optional[int] = None):
        import numpy as np
        import tensorflow as tf
        self.np, self.tf = np, tf
        self.cfg = cfg.copy(SEEDED_STOCHASTIC_LAYERS=True)
        self.batch = batch
        # the draw: the model's initial weights, the synthetic batch and the stochastic layers' noise. The preflight
        # always uses CENSUS_SEED; the calibration of the maths thresholds (NT-326) measures other draws too
        self.seed = CENSUS_SEED if seed is None else int(seed)
        # the price unit: the units check (NT-326) rebuilds the census with every quote-currency quantity times
        # this factor (prices, deltas, the target scale and mean); the window inputs are window-relative
        self.price_mult = float(price_mult)
        self.pred_scale = PRED_SCALE * self.price_mult
        self.pred_mean = PRED_MEAN * self.price_mult
        self.reads: set = set()        # fields read while building and running the base model
        self.loss_reads: set = set()   # fields read by the CustomTrainModel constructor and the loss
        self.opt_reads: set = set()    # fields read by the optimizer builders
        self.step_reads: set = set()   # fields read by one train_step and one test_step (rows only, not the stages)
        self.step_error: Optional[str] = None
        self._base_grad: Optional[Dict[str, float]] = None
        self._base_clip: Optional[Dict[str, float]] = None
        self._base_total: Any = None
        self._base_delta: Optional[Dict[str, float]] = None
        self._base_activated: Optional[Dict[str, float]] = None
        self._activated: Optional[Tuple[List[Any], List[Any]]] = None
        self.base = self._build(self.cfg, record=True)
        self.base_obs = self._loss_obs(self.cfg, self.base, record=True)
        if step:   # one shard runs it (census()): the rows need its reads once, the other shards skip its cost
            self._step_reads()

    # -- model and data
    def _build(self, cfg: Config, *, record: bool = False):
        from neural_trade.models.layers.direction_skip import fit_direction_skip
        from neural_trade.models.layers.trunk_input_norm import fit_trunk_input_norm
        from neural_trade.registries.models import Models
        from neural_trade.training.reset import seeded_stochastic_layers
        from neural_trade.training.unsigned import fit_unsigned_head
        from neural_trade.utils.seeding import seed_everything

        probe = _recording(cfg, self.reads) if record else cfg
        seed_everything(self.seed)
        with seeded_stochastic_layers():
            base = Models.build(getattr(probe, "MODEL_NAME", None), probe)
        data = self._data(base, cfg)
        # what train_and_evaluate does right after building the model, on the census's synthetic windows
        if str(getattr(probe, "TRUNK_INPUT_NORM", "none")).lower() != "none":
            fit_trunk_input_norm(base, data["windows"], batch_size=_FIT_BATCH)
        fit_direction_skip(base, probe, data["windows"], data["y_raw"], data["last_close_all"],
                           batch_size=_FIT_BATCH)
        # NT-320: the unsigned head's skip set to the HAR logistic of the census's labels, as the trainer sets it
        baseline = (fit_unsigned_head(base, probe, data["windows"], data["unsigned_all"], batch_size=_FIT_BATCH)
                    if "unsigned_all" in data else None)
        pred = self._forward(base, data)
        if record:
            probe.__class__ = type(cfg)  # stop recording
        built = {"model": base, "data": data, "pred": pred}
        if baseline is not None:
            built["unsigned_baseline"] = baseline
        return built

    def _data(self, base, cfg: Config):
        """Synthetic, seeded windows in the units train_and_evaluate feeds the model: window-relative inputs, targets
        scaled to unit standard deviation (raw = scaled * PRED_SCALE + PRED_MEAN dollars, about 25 bps per sigma at
        the census price), raw past deltas for the extended trends."""
        np, tf = self.np, self.tf
        rng = np.random.RandomState(self.seed)
        n = _N_WINDOWS
        shape = [n] + [int(d) for d in base.inputs[0].shape[1:]]
        n_h = len(cfg.HORIZON_STEPS)
        n_ext = len(cfg.EXTENDED_TREND_PERIODS)
        x = (np.cumsum(rng.randn(*shape), axis=1) * 0.3).astype("float32")
        y = rng.randn(n, n_h).astype("float32")
        last_close = ((PRICE + rng.randn(n) * 100.0) * self.price_mult).astype("float32")
        ext = (rng.randn(n, n_ext) * self.pred_scale).astype("float32")
        b = self.batch
        out = {
            "windows": x, "y_raw": y * self.pred_scale + self.pred_mean, "last_close_all": last_close,
            "x": tf.constant(x[:b]), "y": tf.constant(y[:b]), "last_close": tf.constant(last_close[:b].reshape(-1, 1)),
            "ext": tf.constant(ext[:b]),
        }
        from neural_trade.core.unsigned import events_of
        events = events_of(cfg)
        if events:   # NT-320: the unsigned head's labels (UNSIGNED_RATE, UNSIGNED_MASKED), from their own stream
            u_rng = np.random.RandomState(self.seed + UNSIGNED_SEED_OFFSET)
            labels = (u_rng.rand(n, n_h, len(events)) < UNSIGNED_RATE).astype("float32")
            labels[u_rng.rand(n, n_h, len(events)) < UNSIGNED_MASKED] = np.nan
            out["unsigned_all"] = labels
            out["unsigned"] = tf.constant(labels[:b])
        return out

    def _forward(self, base, data):
        from neural_trade.training.reset import reset_stateful_rngs
        reset_stateful_rngs(base, self.seed)
        return base(data["x"], training=True)

    def _custom(self, cfg: Config, base, *, record: bool = False, reads: Optional[set] = None):
        """The CustomTrainModel of ``cfg`` over ``base``, built as train_and_evaluate builds it. With ``record``
        the model holds a Config that records every field read by its constructor and its loss, the loss weights
        passed as constructor arguments included (they are read from that Config; NT-338 repair: read from the
        plain Config they went unrecorded, and the census skipped their later stages), and the optimizers are built
        from a Config that records into ``opt_reads``. With ``reads`` the model's Config records into that set
        instead."""
        from neural_trade.training.custom_model import CustomTrainModel
        from neural_trade.training.optim import build_optimizers
        pair = build_optimizers(_recording(cfg, self.opt_reads) if record else cfg)
        model_cfg = (_recording(cfg, self.loss_reads) if record else
                     _recording(cfg, reads) if reads is not None else cfg)
        model = CustomTrainModel(
            base_model=base, pred_scale=self.pred_scale, pred_mean=self.pred_mean,
            lambda_point=model_cfg.LAMBDA_POINT, lambda_local_trend=model_cfg.LAMBDA_LOCAL_TREND,
            lambda_global_trend=model_cfg.LAMBDA_GLOBAL_TREND, lambda_extended_trend=model_cfg.LAMBDA_EXTENDED_TREND,
            lambda_dir=model_cfg.LAMBDA_DIR, config=model_cfg,
            indicator_optimizer=pair.indicator, inputs=base.inputs, outputs=base.outputs)
        model.compile(optimizer=pair.main)
        return model, pair

    def _step_reads(self) -> None:
        """Run one ``train_step`` and one ``test_step`` of the base model on the census batch under a recording
        Config, so that ``used_fields`` also holds what only the training step reads (the learned-period clip
        MOMENTUM_CLIP_MIN/MAX, the metric cadence TRAIN_METRICS_EVERY, PROBE_GRADIENTS). The base model's weights
        and its stochastic layers are restored afterwards, so no observable of the census changes; the reads go
        to ``step_reads`` only, never to the sets that decide a knob's stages. A failure is kept in
        ``step_error`` and reported by :func:`census` as a finding."""
        from neural_trade.training.reset import reset_stateful_rngs
        base, d = self.base["model"], self.base["data"]
        saved = [w.numpy() for w in base.weights]
        try:
            model, _pair = self._custom(self.cfg, base, reads=self.step_reads)
            batch = census_batch(d)
            reset_stateful_rngs(base, self.seed)
            model.train_step(batch)
            model.test_step(batch)
        except Exception as exc:
            logger.exception("preflight census: the training step could not run")
            self.step_error = f"{type(exc).__name__}: {exc}"
        finally:
            for w, value in zip(base.weights, saved):
                w.assign(value)
            reset_stateful_rngs(base, self.seed)

    def _signature(self, base) -> Dict[str, float]:
        np = self.np
        ws = base.trainable_variables
        return {"sig_n_variables": float(len(ws)), "sig_n_params": float(sum(int(np.prod(w.shape)) for w in ws)),
                "sig_weights_l1": float(sum(float(self.tf.reduce_sum(self.tf.abs(w))) for w in ws))}

    # -- observables
    def _loss_obs(self, cfg: Config, built, *, record: bool = False) -> Dict[str, float]:
        """Stage (a): the loss terms at initialisation and the weight signature."""
        from neural_trade.core.horizons import predictive_outputs_type
        model, _pair = self._custom(cfg, built["model"], record=record)
        d = built["data"]
        pred, unsigned = split_unsigned(model, built["pred"], d)
        heads = predictive_outputs_type(model.n_horizons)(*pred)
        comps = model.custom_loss(d["x"], d["y"], pred[:3 * model.n_horizons], d["last_close"], d["ext"],
                                  vacuum_overflow=heads.vacuum_overflow, unsigned=unsigned)
        out = _flat_floats("loss.", comps)
        out.update(self._signature(built["model"]))
        return out

    def _activated_heads(self) -> Tuple[List[Any], List[Any]]:
        """The price and variance heads of the activated state (NT-338): synthetic, deterministic, built once from the
        BASE configuration (a variant never moves the state it is observed in), with every hinge of ``custom_loss``
        past its threshold on every window:

        * the price heads alternate in sign across the horizons (horizon i: ``(-1)^i``), so neighbouring horizons
          disagree in sign: Casimir's interference is about 1, and their cross-horizon correlation over the batch is
          exactly -1, so IFE's ``|corr| - RHO_MAX`` is positive for any RHO_MAX below 1;
        * their size is ``ACTIVATED_AMPLITUDE x max(1, LAMBDA_VAC)`` times a ramp from 1 to 2 over the batch (it
          varies, so a correlation is defined) and falls by a tenth per horizon, so the cross-horizon spread is far
          above the vacuum bandwidth's threshold, at the configured LAMBDA_VAC and at its moved values (x1.5, or 1.0
          from 0), and the coherence term's magnitude-ordering hinge is active;
        * the variance heads are 0.8 to 1.2 x ``ACTIVATED_VARIANCE``, below Casimir's reference variance of 1 (its
          hinge ``relu(-log v)`` is active), and vary over the batch (the hyper-decoherence correlation is defined).
        """
        if self._activated is None:
            np, tf = self.np, self.tf
            n = len(self.cfg.HORIZON_STEPS)
            b = int(self.base["data"]["x"].shape[0])
            ramp = 1.0 + np.arange(b, dtype="float64") / max(b - 1, 1)
            amplitude = ACTIVATED_AMPLITUDE * max(1.0, float(getattr(self.cfg, "LAMBDA_VAC", 0.0) or 0.0))
            prices, variances = [], []
            for i in range(n):
                size = amplitude * (1.0 + 0.1 * (n - 1 - i))
                prices.append(tf.constant(((-1.0) ** i * size * ramp).reshape(-1, 1), dtype=tf.float32))
                variances.append(tf.constant((ACTIVATED_VARIANCE * (0.8 + 0.4 * (ramp - 1.0))).reshape(-1, 1),
                                             dtype=tf.float32))
            self._activated = (prices, variances)
        return self._activated

    def _activated_obs(self, cfg: Config, built) -> Dict[str, float]:
        """Stage (b): the loss terms of ``cfg``'s training model at the activated state of the hinges: the synthetic
        price and variance heads of :meth:`_activated_heads`, with the direction heads and the vacuum overflow of
        ``built``'s own forward (a knob that changes the forward shows at stage (a) already)."""
        from neural_trade.core.horizons import predictive_outputs_type
        model, _pair = self._custom(cfg, built["model"])
        prices, variances = self._activated_heads()
        n = model.n_horizons
        d = built["data"]
        pred, unsigned = split_unsigned(model, built["pred"], d)
        heads = predictive_outputs_type(n)(*pred)
        y_pred: List[Any] = []
        for i in range(n):
            y_pred += [prices[i], pred[3 * i + 1], variances[i]]
        comps = model.custom_loss(d["x"], d["y"], y_pred, d["last_close"], d["ext"],
                                  vacuum_overflow=heads.vacuum_overflow, unsigned=unsigned)
        return _flat_floats("activated.", comps)

    def _gradients(self, cfg: Config, built):
        """``cfg``'s training model over ``built`` and its gradients as ``train_step`` takes them: one forward with
        ``training=True`` under a tape, the gradients of ``custom_loss(...).total`` in the order of the model's
        trainable variables. Returns ``(model, variables, grads, total)``."""
        tf = self.tf
        from neural_trade.core.horizons import predictive_outputs_type
        from neural_trade.training.reset import reset_stateful_rngs
        model, _pair = self._custom(cfg, built["model"])
        d = built["data"]
        reset_stateful_rngs(built["model"], self.seed)
        with tf.GradientTape() as tape:
            pred, unsigned = split_unsigned(model, model(d["x"], training=True), d)
            heads = predictive_outputs_type(model.n_horizons)(*pred)
            comps = model.custom_loss(d["x"], d["y"], pred[:3 * model.n_horizons], d["last_close"], d["ext"],
                                      vacuum_overflow=heads.vacuum_overflow, unsigned=unsigned)
        variables = model.trainable_variables
        return model, variables, tape.gradient(comps.total, variables), comps.total

    def _grad_obs(self, cfg: Config, built, *, keep: bool = False) -> Dict[str, float]:
        """Stage (d): the gradient norms of the variant, per variable group and in all."""
        tf = self.tf
        model, variables, grads, total = self._gradients(cfg, built)
        out: Dict[str, float] = {}
        main = [g for g, v in zip(grads, variables) if g is not None and id(v) not in model._indicator_var_ids]
        ind = [g for g, v in zip(grads, variables) if g is not None and id(v) in model._indicator_var_ids]
        out["grad.norm_main"] = float(tf.linalg.global_norm(main)) if main else 0.0
        out["grad.norm_indicator"] = float(tf.linalg.global_norm(ind)) if ind else 0.0
        for i, (g, _v) in enumerate(zip(grads, variables)):
            out[f"grad.var{i}"] = 0.0 if g is None else float(tf.norm(tf.convert_to_tensor(g)))
        if keep:
            self._grads = (variables, grads, set(model._indicator_var_ids))
            self._base_total = total
        return out

    def _base_gradients(self) -> None:
        """The base configuration's gradients (``_grads``, ``_base_total``) and their gradient-stage observables
        (``_base_grad``), computed once: the clip, gradient and update stages share them."""
        if self._base_grad is None:
            self._base_grad = self._grad_obs(self.cfg, self.base, keep=True)

    def _clip_obs(self, cfg: Config, built) -> Dict[str, float]:
        """Stage (c), NT-380: the base gradients through the variant's own gradient clip. The clip is the code
        ``train_step`` runs between the gradients and the optimizers, :meth:`CustomTrainModel._guard_and_clip` (the
        finite guard, the split into the two optimizer groups and each group's clip at the model's
        ``grad_clip_norm``, which its constructor sets from GRAD_CLIP_NORM), called here, never a copy of its formula.
        Each group's gradients are first scaled to the global norm ``CLIP_AMPLITUDE x max(1, GRAD_CLIP_NORM)`` of the
        base configuration, above the base clip and its moved value, so that the clip acts (the census batch's own
        gradients may be below it). The observables are the norms of the two clipped groups: the clip keeps each
        group's direction, which the gradient stage observes. Like the update stage it sees the base gradients and
        the variant's own code, so it costs no forward or backward pass of the variant; a knob that changes the
        gradients themselves shows at the gradient stage after it."""
        tf = self.tf
        self._base_gradients()
        _variables, grads, _ind_ids = self._grads
        model, _pair = self._custom(cfg, built["model"])
        mine = model.trainable_variables
        if len(mine) != len(grads) or any(g is not None and tuple(g.shape) != tuple(v.shape)
                                          for g, v in zip(grads, mine)):
            raise RuntimeError("the gradient-clip stage needs the variant's trainable variables to have the base's "
                               "shapes (a knob that changes them shows at the loss stage, in the weight signature)")
        target = CLIP_AMPLITUDE * max(1.0, float(getattr(self.cfg, "GRAD_CLIP_NORM", 0.0) or 0.0))
        ind_ids = model._indicator_var_ids
        scaled = [None if g is None else tf.convert_to_tensor(g) for g in grads]
        for indicator in (False, True):
            idx = [i for i, v in enumerate(mine) if scaled[i] is not None and (id(v) in ind_ids) == indicator]
            norm = float(tf.linalg.global_norm([scaled[i] for i in idx])) if idx else 0.0
            if norm > 0.0 and math.isfinite(norm):
                for i in idx:
                    scaled[i] = scaled[i] * (target / norm)
        nn_gvs, ind_gvs, _norm = model._guard_and_clip(scaled, self._base_total)
        return {f"clip.norm_{tag}": float(tf.linalg.global_norm([g for g, _v in gvs])) if gvs else 0.0
                for tag, gvs in (("main", nn_gvs), ("indicator", ind_gvs))}

    def _opt_obs(self, cfg: Config, built) -> Dict[str, float]:
        """Stage (e): the parameter change after a fixed gradient sequence through the variant's optimizers."""
        tf, np = self.tf, self.np
        from neural_trade.training.optim import build_optimizers
        self._base_gradients()
        variables, grads, ind_ids = self._grads
        pair = build_optimizers(cfg)
        # fresh variables of the same shapes: applying updates to the real ones would change the baseline
        shadow = [tf.Variable(np.full(v.shape, 0.1, dtype="float32"), trainable=True) for v in variables]
        main_idx = [i for i, v in enumerate(variables) if grads[i] is not None and id(v) not in ind_ids]
        ind_idx = [i for i, v in enumerate(variables) if grads[i] is not None and id(v) in ind_ids]
        for c in _OPT_SEQUENCE:
            if main_idx:
                pair.main.apply_gradients([(tf.convert_to_tensor(grads[i]) * c, shadow[i]) for i in main_idx])
            if ind_idx:
                pair.indicator.apply_gradients([(tf.convert_to_tensor(grads[i]) * c, shadow[i]) for i in ind_idx])
        out: Dict[str, float] = {}
        for tag, idx in (("main", main_idx), ("indicator", ind_idx)):
            if idx:
                out[f"update.norm_{tag}"] = float(tf.linalg.global_norm([shadow[i] - 0.1 for i in idx]))
                out[f"update.sum_{tag}"] = float(sum(float(tf.reduce_sum(shadow[i] - 0.1)) for i in idx))
        return out

    # -- one knob
    def _stages(self, spec, var_cfg: Config, built) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """The first stage, cheapest first, whose observables differ between the base and ``var_cfg`` (over the model
        ``built``): ``(the observable that changed most there, the stage)``, or ``(None, None)``.

        Every knob goes through every stage until one shows an effect, a declared-inactive knob included (NT-338): a
        declaration that any stage contradicts is stale, at whatever stage the knob acts (a learning rate or a decay
        only on the updates, a straight-through gradient scale only on the gradients, the clip only on the clipped
        gradients). A stage is skipped only when it provably cannot move: the stages after the first (the activated
        state, the clip, the gradients) for a knob that neither the model build nor the training model's constructor
        and loss read (the clip runs in the training model, at the value its constructor read), and the update stage
        for a knob the optimizer builders do not read (it sees only the base gradients and the variant's optimizers,
        which read the same fields with the same values as the base's when the knob is not one of them)."""
        reads_loss = spec.name in self.reads or spec.name in self.loss_reads
        effect = _first_difference(self.base_obs, self._loss_obs(var_cfg, built))
        if effect is not None:
            return effect, "loss"
        if reads_loss:
            if self._base_activated is None:
                self._base_activated = self._activated_obs(self.cfg, self.base)
            effect = _first_difference(self._base_activated, self._activated_obs(var_cfg, built))
            if effect is not None:
                return effect, "activated_loss"
            if self._base_clip is None:
                self._base_clip = self._clip_obs(self.cfg, self.base)
            effect = _first_difference(self._base_clip, self._clip_obs(var_cfg, built))
            if effect is not None:
                return effect, "gradient_clip"
            self._base_gradients()
            effect = _first_difference(self._base_grad, self._grad_obs(var_cfg, built))
            if effect is not None:
                return effect, "gradient"
        if spec.name in self.opt_reads:
            if self._base_delta is None:
                self._base_delta = self._opt_obs(self.cfg, self.base)
            effect = _first_difference(self._base_delta, self._opt_obs(var_cfg, built))
            if effect is not None:
                return effect, "optimizer_update"
        return None, None

    def knob(self, spec) -> Dict[str, Any]:
        cfg_dict = self.cfg.to_dict()
        inactive, strict = spec.inactive_rule(cfg_dict)
        row: Dict[str, Any] = {"value": getattr(self.cfg, spec.name)}
        if spec.census_exempt:
            row.update(status="exempt", reason=spec.census_exempt)
            if inactive:
                row["declared_inactive"] = inactive
            return row
        new = _move(spec, self.cfg)
        if new is None:
            row.update(status="not_moved", reason="no valid second value inside the declared range")
            return row
        var_cfg = self.cfg.copy(**{spec.name: new})
        row["moved_to"] = new
        t0 = time.perf_counter()
        rebuilt = spec.name in self.reads
        row["rebuilt_model"] = rebuilt
        effect, stage = self._stages(spec, var_cfg, self._build(var_cfg) if rebuilt else self.base)
        if effect is None and not (inactive and strict):
            # NT-386: about to be reported as no_effect. A continuous knob is moved further first, since a weight small
            # beside the others moves no observable by the relative tolerance at x1.5 (_escalated_moves). A knob the
            # code does not read moves nothing at any value, so this adds no false effect. A further move that cannot
            # be observed for a reason other than the machine ends the escalation and leaves the no_effect.
            tried: List[float] = []
            for value in _escalated_moves(spec, self.cfg, new):
                tried.append(value)
                try:
                    far = self.cfg.copy(**{spec.name: value})
                    effect, stage = self._stages(spec, far, self._build(far) if rebuilt else self.base)
                except Exception as exc:
                    if is_infrastructure_exception(exc):
                        raise
                    logger.warning("preflight census: %s could not be observed at %r", spec.name, value, exc_info=True)
                    row["escalation_error"] = f"{type(exc).__name__}: {exc}"
                    break
                if effect is not None:
                    row["escalated_to"] = value
                    break
            if effect is None and tried:
                row["escalated"] = tried
        row["seconds"] = round(time.perf_counter() - t0, 3)
        if effect is not None:
            row.update(effect=effect, stage=stage)
            row["status"] = "effect"
            if inactive:
                row["declared_inactive"] = inactive
                if strict:
                    row["status"] = "stale_declaration"
                    row["reason"] = inactive
        elif inactive and strict:
            row.update(status="declared_inactive", reason=inactive)
        else:
            # a non-strict declaration (a hinge that is 0 at initialisation) does not excuse a knob that moves nothing
            # even at the activated state of the hinges (NT-338)
            row["status"] = "no_effect"
            if inactive:
                row["declared_inactive"] = inactive
                row["reason"] = inactive
        return row


def shard_knobs(names: Sequence[str], heavy: Any, k: int) -> List[List[str]]:
    """The knobs of each of ``k`` census shards (shard ``i`` runs ``result[i]``). Round robin over the knobs that
    rebuild the model (``heavy``, the costliest) and then the rest, in order. Shard 0 also runs the census's training
    step (one ``train_step`` and one ``test_step``, about one rebuilt knob's cost), so it gives its last light knob
    (its last knob, when it has no light one) to the shard with the fewest (NT-338): it holds one knob fewer than the
    plain round robin gives it, and the cold census keeps a margin under load. Every shard computes the same split."""
    heavy = set(heavy)
    order = [n for n in names if n in heavy] + [n for n in names if n not in heavy]
    parts: List[List[str]] = [[] for _ in range(max(1, int(k)))]
    for j, n in enumerate(order):
        parts[j % len(parts)].append(n)
    if len(parts) > 1 and parts[0]:
        light = [n for n in parts[0] if n not in heavy]
        moved = (light or parts[0])[-1]
        parts[0].remove(moved)
        target = min(range(1, len(parts)), key=lambda s: (len(parts[s]), -s))
        parts[target].append(moved)
    return parts


def census(cfg: Config, *, fields: Optional[Sequence[str]] = None, batch: int = 12,
           shard: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Run the knob census in this process (the training preflight runs it in subprocesses: :func:`run_census`).

    ``fields`` restricts it to named knobs (tests). ``shard=(i, k)`` runs only the i-th of k balanced parts of the
    knobs (:func:`shard_knobs`: the knobs that rebuild the model, which cost most, are spread first, and shard 0,
    which also runs the training step, holds one knob fewer); every shard observes its own baseline. Returns
    ``{"fields": {name: row}, "findings": [...], ...}``.
    """
    t0 = time.perf_counter()
    from neural_trade.registries import load_all
    load_all(cfg, strict=False)   # the built-in registries and PLUGINS_DIR: a plugin model, loss or optimizer resolves
    specs = Config.field_specs()
    names = [n for n, s in specs.items() if s.is_knob] if fields is None else list(fields)
    c = _Census(cfg, batch=batch, step=shard is None or int(shard[0]) == 0)
    if shard is not None:
        i, k = int(shard[0]), int(shard[1])
        names = shard_knobs(names, c.reads, k)[i]
    rows: Dict[str, Any] = {}
    findings: List[Finding] = []
    if c.step_error is not None:  # (shard 0 only runs the step) the rows would miss what only the training step reads: never a silent pass
        machine = is_infrastructure_failure(None, c.step_error)
        findings.append(Finding(INFRA_KIND if machine else "census_error", "(train_step)",
                                "the census could not run one training step on its batch, so the fields only the "
                                f"step reads are unknown: {c.step_error}"
                                + (" (the machine ran out of memory, not a finding about the config)" if machine
                                   else "")))
    for name in names:
        spec = specs[name]
        try:
            row = c.knob(spec)
        except Exception as exc:  # a knob the census cannot observe is a finding, never a silent pass
            logger.exception("preflight census failed on %s", name)
            row = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            if is_infrastructure_exception(exc):   # NT-365: the machine, not the config (run_census retries it)
                row["status"] = INFRA_KIND
                findings.append(Finding(INFRA_KIND, name, f"{name}: the census could not observe it because the "
                                        f"machine ran out of memory, not because of the config: {exc!r}"))
            else:
                findings.append(Finding("census_error", name, f"{name}: the census could not observe it: {exc!r}"))
        rows[name] = row
        if row["status"] == "no_effect":
            further = (" or further, to " + ", ".join(f"{v:g}" for v in row["escalated"])
                       if row.get("escalated") else "")
            # NT-386 repair: what was measured, not why (a value float32 holds as 0 is read, and moves nothing)
            what = (f"moving it from {row['value']!r} to {row['moved_to']!r}{further} changed no initial loss term, "
                    f"no loss term at the activated state of the hinges, no clipped gradient norm, no gradient norm "
                    f"and no optimizer update on the census batch by more than the census's tolerance"
                    + (f" (a further move could not be observed: {row['escalation_error']})"
                       if row.get("escalation_error") else ""))
            if row.get("declared_inactive"):    # a non-strict (hinge) declaration: the activated state must show it
                text = (f"{name} is declared a term that is 0 at initialisation ({row['declared_inactive']}), but "
                        f"{what}: nothing the census measures depends on it at these values")
            else:
                text = (f"{name}: {what}. Nothing the census measures depends on it at these values: the code may not "
                        f"read it, or it may be inactive in this configuration (then declare that in Config, "
                        f"inactive_when=..., with the reason)")
            findings.append(Finding("no_effect", name, text, detail={
                "moved_to": row["moved_to"], **({"escalated": row["escalated"]} if row.get("escalated") else {})}))
        elif row["status"] == "effect" and "escalated_to" in row:
            # NT-386 repair: observed only at a further move, so at its configured value its effect is below what the
            # census resolves; a note, never blocking
            findings.append(Finding(
                "below_resolution", name,
                f"{name}: moving it from {row['value']!r} to {row['moved_to']!r} changed no observable of the census "
                f"by more than its tolerance; it showed only when moved further, to {row['escalated_to']!r} "
                f"({row['stage']}: {row['effect']['observable']}). At its configured value its effect is below what "
                f"the census resolves (a note: it does not block)",
                level="note", detail={"value": row["value"], "moved_to": row["moved_to"],
                                      "escalated_to": row["escalated_to"], "stage": row["stage"],
                                      "observable": row["effect"]["observable"]}))
        elif row["status"] == "stale_declaration":
            findings.append(Finding(
                "stale_declaration", name, f"{name} is declared inactive here ({row['reason']}) but moving it "
                f"changes {row['effect']['observable']}: the declaration is stale", detail=row["effect"]))
    return {"version": PREFLIGHT_VERSION, "seconds": round(time.perf_counter() - t0, 3), "seed": c.seed,
            "batch": batch, "knobs": len(names), "fields": rows, "findings": [f.to_dict() for f in findings],
            "base_model_reads": sorted(c.reads), "train_step_reads": sorted(c.step_reads),
            "used_fields": sorted(c.reads | c.loss_reads | c.opt_reads | c.step_reads)}


# ------------------------------------------------------------------------------------ the cache and the subprocess
_CODE_HASH: Optional[str] = None
#: Config fields the census provably never reads (it builds synthetic windows): the seed, the mode itself, the
#: data layout and selection and the training budget (EPOCH_SELECT_METRIC, NT-103, too: only the fit's callbacks read
#: it); SEEDED_STOCHASTIC_LAYERS, which the census sets to true whatever the run asks; and the training monitor's mode
#: and thresholds file (NT-363: read only by the monitor callback the trainer builds, the screen's output checks and
#: the reports, never by the model, the losses, the optimizers or the training step the census runs). They are left out
#: of the cache keys so that the folds and seeds of a scenario, the slices of a screen (DATA_END) and the monitor
#: variants of one network share one census. Everything else is in the keys.
_NO_KEY = {"SEED", "PREFLIGHT", "EPOCHS", "EARLY", "FOLD_INDEX", "N_FOLDS", "FOLD_LAYOUT", "FOLD_STARTS", "TRAIN_MINUTES",
           "VAL_MINUTES", "CAL_MINUTES", "TEST_MINUTES", "MAX_SEQUENCE_COUNT", "SHUFFLE_BUFFER", "CSV_PATH",
           "DATA_END", "DATA_END_PROTECTED_DAYS", "SEEDED_STOCHASTIC_LAYERS", "EPOCH_SELECT_METRIC", "MONITOR_MODE",
           "MONITOR_THRESHOLDS"}


def _code_hash() -> str:
    global _CODE_HASH
    if _CODE_HASH is None:
        root = Path(__file__).resolve().parent.parent
        h = hashlib.sha256()
        for pkg in _CODE_PACKAGES:
            for p in sorted((root / pkg).rglob("*.py")):
                h.update(p.relative_to(root).as_posix().encode())
                h.update(p.read_bytes())
        for rel in _CODE_FILES:
            h.update(rel.encode())
            h.update((root / rel).read_bytes())
        _CODE_HASH = h.hexdigest()
    return _CODE_HASH


def _plugins_hash(directory) -> Optional[str]:
    """Hash of the plugin sources the config loads (an edited plugin recomputes the census)."""
    if not directory or not Path(directory).is_dir():
        return None
    h = hashlib.sha256()
    for p in sorted(Path(directory).rglob("*.py")):
        h.update(p.relative_to(directory).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def continuous_knobs() -> Tuple[str, ...]:
    """The knobs whose value is a continuous number (``FieldSpec.type`` float, no choices): the learning rate, the
    loss weights, the betas, the multipliers, the thresholds. The knob census is keyed by their zero or non-zero state
    only (:func:`census_key`, NT-338)."""
    return tuple(n for n, s in Config.field_specs().items() if s.is_knob and s.type == "float" and s.choices is None)


def _census_values(cfg: Config) -> Dict[str, Any]:
    """The Config values a census can depend on: every field but the paths (PLUGINS_DIR kept) and :data:`_NO_KEY`."""
    specs = Config.field_specs()
    return {k: v for k, v in cfg.to_dict().items()
            if k not in _NO_KEY and (specs[k].group != "paths" or k == "PLUGINS_DIR")}


def _zero_state(value) -> str:
    return "zero" if float(value) == 0.0 else "non-zero"


def _knob_key(cfg: Config, fields: Optional[Sequence[str]], exact: bool) -> str:
    import tensorflow as tf
    specs = Config.field_specs()
    values = _census_values(cfg)
    if not exact:
        for name in continuous_knobs():
            if name in values:
                values[name] = _zero_state(values[name])
    as_dict = cfg.to_dict()
    declared = {n: list(s.inactive_rule(as_dict)) for n, s in specs.items() if s.is_knob}
    blob = json.dumps({"v": PREFLIGHT_VERSION, "part": "knob census", "cfg": values, "declared": declared,
                       "code": _code_hash(), "tf": tf.__version__, "fields": sorted(fields) if fields else None,
                       "plugins": _plugins_hash(getattr(cfg, "PLUGINS_DIR", None))},
                      sort_keys=True, default=str)
    return ("exact-" if exact else "") + hashlib.sha256(blob.encode()).hexdigest()[:32]


def census_key(cfg: Config, fields: Optional[Sequence[str]] = None, *, calibrated: bool = True) -> str:
    """The shared cache key of the knob census of ``cfg`` (:func:`census`): the census-relevant Config values (every
    field except the paths and :data:`_NO_KEY`), with every continuous knob (:func:`continuous_knobs`) reduced to its
    zero or non-zero state; the declared state of every knob (the ``inactive_when`` rule that applies, if any); the
    sources of the packages it exercises, the TF version, the plugins, and the knobs asked for (all by default).

    Two configurations that differ only in continuous knob values, each keeping its zero or non-zero state and every
    knob its declared state, share one census here (NT-338), so the trials of a sweep pay one cold census instead of
    one each: the census asks whether the code reads a knob, which its value does not decide in most cases. It can,
    though: an effect counts only above a relative tolerance, so a weight that is small against the others can show
    none (qa-deep of NT-338: LAMBDA_DIR at the corners of the screen campaign's block B, before the constructor's
    reads were recorded). So only a result without any finding is shared (:func:`run_census`); a configuration's
    own result is kept under :func:`census_exact_key`. The mathematics at initialisation measure the exact values and
    have their own key (:func:`maths_key`); ``calibrated`` is kept for the callers of the old signature and does not
    enter this key."""
    return _knob_key(cfg, fields, exact=False)


def census_exact_key(cfg: Config, fields: Optional[Sequence[str]] = None) -> str:
    """The cache key of the knob census computed on exactly ``cfg``'s values: :func:`census_key` with every continuous
    knob's value as it is. Its entry is ``cfg``'s own result, findings included, and is served only to ``cfg``."""
    return _knob_key(cfg, fields, exact=True)


def maths_key(cfg: Config, *, calibrated: bool = True) -> str:
    """Cache key of the mathematics at initialisation of ``cfg`` (NT-326, ``training/preflight_maths.py``): the exact
    census-relevant Config values (the maths judge the loss weights the first step uses and fit one batch at the
    configured learning rate, so a value is never reduced to its zero state here), the thresholds file, whether the
    run calibrates its loss weights, the sources, the TF version and the plugins."""
    import tensorflow as tf
    from neural_trade.training.preflight_maths import thresholds_hash
    blob = json.dumps({"v": PREFLIGHT_VERSION, "part": "maths", "cfg": _census_values(cfg), "code": _code_hash(),
                       "tf": tf.__version__, "maths": [thresholds_hash(), bool(calibrated)],
                       "plugins": _plugins_hash(getattr(cfg, "PLUGINS_DIR", None))},
                      sort_keys=True, default=str)
    return "maths-" + hashlib.sha256(blob.encode()).hexdigest()[:32]


def shared_from(entry: Mapping[str, Any], cfg: Config) -> Dict[str, Any]:
    """The continuous knobs whose value in ``cfg`` differs from the configuration the cached knob census ``entry`` was
    computed on (its ``continuous_values``): ``{name: {"census": value there, "this_config": value here}}``. Empty
    when the census was computed on these values."""
    computed = entry.get("continuous_values") or {}
    now = cfg.to_dict()
    return {n: {"census": v, "this_config": now.get(n)} for n, v in sorted(computed.items()) if now.get(n) != v}


#: cache entries older than this are deleted, and the oldest go first above CACHE_MAX_BYTES
CACHE_MAX_AGE_DAYS = 30
CACHE_MAX_BYTES = 50 * 1024 * 1024


def _cache_dir() -> Path:
    """``NT_PREFLIGHT_CACHE``, else ``<repo>/runs/preflight_cache`` (D:, ignored by git), else the temp directory."""
    env = os.environ.get(CACHE_ENV)
    if env:
        return Path(env)
    repo = Path(__file__).resolve().parents[3]
    if (repo / "runs").is_dir():
        return repo / "runs" / "preflight_cache"
    return Path(tempfile.gettempdir()) / "neural_trade_preflight_cache"


def prune_cache(directory: Path, *, max_age_days: float = CACHE_MAX_AGE_DAYS,
                max_bytes: int = CACHE_MAX_BYTES) -> int:
    """Delete cache entries older than ``max_age_days``, then the oldest until the folder is at most ``max_bytes``.
    Returns how many entries were deleted (never raises)."""
    deleted = 0
    try:
        files = sorted((p for p in Path(directory).glob("*.json")), key=lambda p: p.stat().st_mtime)
        now = time.time()
        keep = []
        for p in files:
            if now - p.stat().st_mtime > max_age_days * 86400:
                p.unlink(missing_ok=True)
                deleted += 1
            else:
                keep.append(p)
        total = sum(p.stat().st_size for p in keep)
        for p in keep:
            if total <= max_bytes:
                break
            total -= p.stat().st_size
            p.unlink(missing_ok=True)
            deleted += 1
    except OSError:
        logger.debug("preflight cache pruning failed", exc_info=True)
    return deleted


def _workers() -> int:
    """How many knob-census subprocesses (shards) are asked for (NT_PREFLIGHT_WORKERS, default a quarter of the
    logical CPUs, at most 5). Without NT_PREFLIGHT_WORKERS the free commit charge may lower it (NT-440,
    :func:`side_by_side_plan`)."""
    try:
        return max(1, int(os.environ[WORKERS_ENV]))
    except (KeyError, ValueError):
        return max(1, min(5, (os.cpu_count() or 4) // 4))


def _workers_asked() -> Optional[str]:
    """Why the knob shards were set by hand (``NT_PREFLIGHT_WORKERS=k``), or None when they come from the CPU count."""
    try:
        return f"{WORKERS_ENV}={max(1, int(os.environ[WORKERS_ENV]))}"
    except (KeyError, ValueError):
        return None


def _free_commit_gb() -> Optional[float]:
    """NT-440: the machine's free commit charge in GiB, the commit limit less the commit charge (``GetPerformanceInfo``,
    as ``RUNBOOK`` "Traps on this machine" reads them): what Windows can still promise before the page file grows. None
    where there is no such reading (not Windows, or the call failed): the preflight then runs as before NT-440."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _Performance(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
                "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable", "SystemCache",
                "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")] + [(n, wintypes.DWORD) for n in (
                    "HandleCount", "ProcessCount", "ThreadCount")]

        info = _Performance()
        info.cb = ctypes.sizeof(_Performance)
        if not ctypes.WinDLL("psapi").GetPerformanceInfo(ctypes.byref(info), info.cb):
            return None
        return (int(info.CommitLimit) - int(info.CommitTotal)) * int(info.PageSize) / 2 ** 30
    except Exception:   # the reading only limits the subprocesses: without it they run as before
        logger.debug("preflight: no reading of the free commit charge", exc_info=True)
        return None


def _commit_reserve_gb() -> float:
    """NT-440: the free commit charge (GiB) the preflight's subprocesses leave alone (NT_PREFLIGHT_COMMIT_RESERVE_GB,
    default :data:`COMMIT_RESERVE_GB`)."""
    try:
        return max(0.0, float(os.environ[COMMIT_RESERVE_ENV]))
    except (KeyError, ValueError):
        return COMMIT_RESERVE_GB


def _shard_commit_gb(k: int) -> float:
    """NT-440: the measured peak commit (GiB) of one knob-census shard when the knobs are split over ``k`` shards: the
    measurement at the nearest measured k at or below ``k`` (a shard of more knobs builds more models), the smallest
    measured k below all of them."""
    measured = sorted(CENSUS_SHARD_COMMIT_GB)
    below = [m for m in measured if m <= int(k)]
    return float(CENSUS_SHARD_COMMIT_GB[below[-1] if below else measured[0]])


def _waves(sizes: Sequence[float], budget: float) -> List[List[int]]:
    """NT-440: the jobs (indices into ``sizes``) in waves whose sizes add up to at most ``budget``, filled largest first
    (first fit). A job larger than the budget runs alone, so every job runs and each wave runs at least one."""
    waves: List[List[int]] = []
    room: List[float] = []
    for i in sorted(range(len(sizes)), key=lambda j: (-float(sizes[j]), j)):
        for w, left in enumerate(room):
            if float(sizes[i]) <= left:
                waves[w].append(i)
                room[w] = left - float(sizes[i])
                break
        else:
            waves.append([i])
            room.append(float(budget) - float(sizes[i]))
    return [sorted(w) for w in waves]


def side_by_side_plan(k: int, maths_parts: Sequence[str], knobs: bool, asked: Optional[str]) -> Dict[str, Any]:
    """NT-440: how many of the preflight's subprocesses run side by side, and why.

    ``k`` is the knob-census shards asked for, ``maths_parts`` the mathematics subprocesses that run (their keys in
    :data:`MATHS_COMMIT_GB`), ``knobs`` whether the knob census runs, ``asked`` why ``k`` was set by hand (the caller's
    ``workers`` or NT_PREFLIGHT_WORKERS: then the memory is not consulted, as before NT-440), or None.

    Otherwise each subprocess counts at its measured peak commit (:func:`_shard_commit_gb`, :data:`MATHS_COMMIT_GB`),
    the mathematics' in the same budget, and the budget is the free commit charge (:func:`_free_commit_gb`) less the
    reserve (:func:`_commit_reserve_gb`). Every job runs side by side, as before NT-440, when the budget holds them all
    or when there is no reading. Else the knob census takes fewer shards, down to one (fewer shards cost less in all:
    each builds the base model once). When even one shard and the mathematics do not fit, the jobs run in waves that
    each fit, one at a time at the least (:func:`_waves`). The census result does not depend on the shards
    (``tests/test_preflight_side_by_side.py``).

    Returns ``{"knob_shards", "maths_subprocesses", "jobs", "at_once", "waves" (lists of job indices in the order
    :func:`_run_census` builds the jobs, the mathematics first; None: all at once), "reason", "free_commit_gb",
    "reserve_gb", "need_gb", "asked_shards"}``."""
    k = max(1, int(k))
    maths_gb = [float(MATHS_COMMIT_GB[p]) for p in maths_parts]

    def sizes(shards: int) -> List[float]:
        return maths_gb + ([_shard_commit_gb(shards)] * shards if knobs else [])

    free = None if asked else _free_commit_gb()
    reserve = _commit_reserve_gb()
    plan: Dict[str, Any] = {"asked_shards": k, "maths_subprocesses": len(maths_gb), "reserve_gb": reserve,
                            "free_commit_gb": None if free is None else round(free, 2), "waves": None}
    shards = k
    if asked:
        reason = f"{asked}: the memory is not consulted"
    elif free is None:
        reason = "no reading of the free commit charge on this platform: all side by side, as before NT-440"
    else:
        budget = free - reserve
        if not sizes(k) or sum(sizes(k)) <= budget:     # (no job at all: nothing to limit)
            reason = (f"room: they need {sum(sizes(k)):.1f} GiB, and {free:.1f} GiB of commit charge is free with "
                      f"{reserve:g} GiB kept in reserve")
        else:
            fits = [j for j in range(k - 1, 0, -1) if knobs and sum(sizes(j)) <= budget]
            shards = fits[0] if fits else 1 if knobs else k
            if fits:
                reason = (f"memory: {shards} knob shard(s) instead of {k}, so that they need {sum(sizes(shards)):.1f} "
                          f"GiB of the {free:.1f} GiB free, {reserve:g} GiB kept in reserve")
            else:
                plan["waves"] = _waves(sizes(shards), budget)
                reason = (f"memory: {sum(sizes(shards)):.1f} GiB needed, {free:.1f} GiB free with {reserve:g} GiB kept "
                          f"in reserve, so {len(plan['waves'])} waves of at most "
                          f"{max(len(w) for w in plan['waves'])} subprocess(es)")
    n_jobs = len(sizes(shards))
    plan.update(knob_shards=shards if knobs else 0, jobs=n_jobs, need_gb=round(sum(sizes(shards)), 2),
                at_once=n_jobs if plan["waves"] is None else max(len(w) for w in plan["waves"]), reason=reason)
    return plan


def _retry_waves(sizes: Sequence[float], asked: Optional[str]) -> Tuple[Optional[List[List[int]]], Dict[str, Any]]:
    """NT-440: the waves of the jobs that run again after a machine failure (NT-365), from a fresh reading of the free
    commit charge: None (all at once) when they were set by hand, when there is no reading, or when they fit."""
    free = None if asked else _free_commit_gb()
    note: Dict[str, Any] = {"jobs": len(sizes), "free_commit_gb": None if free is None else round(free, 2)}
    if free is None or sum(sizes) <= free - _commit_reserve_gb():
        note["at_once"] = len(sizes)
        return None, note
    waves = _waves(sizes, free - _commit_reserve_gb())
    note["at_once"] = max(len(w) for w in waves)
    return waves, note


def _cache_read(path: Path) -> Optional[Dict[str, Any]]:
    """A cache entry, or None when it is missing or unreadable (then it is recomputed)."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("unreadable preflight cache entry %s: recomputing", path)
        return None


def _cache_write(path: Path, entry: Mapping[str, Any]) -> None:
    """Write a cache entry atomically, then prune the folder (telemetry: never raises)."""
    if not servable(entry):    # NT-381: a failed census is never cached (and never served: _lookup)
        return
    try:
        from neural_trade.utils.atomic import atomic_write_text
        atomic_write_text(path, json.dumps(entry, default=str))   # retried while a reader holds it (Windows)
        prune_cache(path.parent)
    except OSError:
        logger.warning("could not write the preflight cache entry %s", path, exc_info=True)


# ------------------------------------------------------------------------------------ one census per key (NT-381)
#: seconds between two looks at a lock another process holds
LOCK_POLL_S = 0.5


def _pid_alive(pid: int) -> bool:
    """Whether process ``pid`` still runs (a lock whose holder died is taken over at once). Never signals it."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5                   # access denied: it exists
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259                              # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _lock_is_stale(path: Path, stale_after: float) -> bool:
    """A lock is stale when its holder process no longer runs, or it is older than ``stale_after`` seconds (a hung
    holder). An unreadable lock (being written) is not stale until it is old."""
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return False                       # gone: the next attempt takes it
    if age > stale_after:
        return True
    try:
        pid = int(json.loads(path.read_text(encoding="utf-8")).get("pid", 0))
    except (OSError, ValueError, AttributeError):
        return False
    return not _pid_alive(pid)


class _CensusLock:
    """An exclusive lock file ``<cache>/<key>.lock`` (created with ``O_EXCL``, which is atomic on Windows as on POSIX),
    so that the processes that need the census of one key (the shards of a screen, NT-381) compute it once: the
    others wait, then read the cache the holder wrote. A lock whose holder died or that is older than
    ``stale_after`` is taken over. ``waited`` says whether another process held it. If the folder cannot hold a lock
    (an OSError other than "exists"), the census runs without one, as before NT-381: a lock never blocks a run.
    Two waiters that take over one stale lock at the same moment may both compute: the cost of before, not an error.

    NT-402: a waiter also stops after ``max_wait`` seconds of its own clock (default ``stale_after``) and computes
    without the lock (``expired``; the holder's lock file is left alone). The lock's age bounds the wait on one live
    holder already; this bounds the cases its age does not: a lock file dated in the future, and a waiter that loses
    the race for the free lock to one new holder after another."""

    def __init__(self, path: Path, stale_after: float, *, max_wait: Optional[float] = None):
        self.path, self.stale_after = Path(path), float(stale_after)
        self.max_wait = float(stale_after) if max_wait is None else float(max_wait)
        self.held = False
        self.waited = False
        self.expired = False

    def __enter__(self) -> "_CensusLock":
        start = time.monotonic()
        while True:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if _lock_is_stale(self.path, self.stale_after):
                    logger.warning("preflight: taking over the stale census lock %s", self.path)
                    try:
                        self.path.unlink()
                    except OSError:
                        pass
                    continue
                waited_s = time.monotonic() - start
                if waited_s > self.max_wait:
                    logger.warning("preflight: waited %.0f s for the census lock %s, whose holder still runs and is "
                                   "not stale by the lock's age; computing without the lock", waited_s, self.path)
                    self.expired = True
                    return self
                if not self.waited:
                    logger.info("preflight: another process computes this census (%s); waiting for it",
                                self.path.name)
                self.waited = True
                time.sleep(LOCK_POLL_S)
                continue
            except OSError:
                logger.warning("preflight: no census lock at %s; computing without one", self.path, exc_info=True)
                return self
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"pid": os.getpid(), "created": time.time()}))
            self.held = True
            return self

    def touch(self) -> None:
        """NT-440 repair: the holder marks its progress (before each wave of its subprocesses, :func:`_run_planned`),
        so the lock's age, which a waiter takes past ``stale_after`` for a hung holder, counts from its last wave. A
        holder whose waves each end within their own deadline is then never taken over by its age; a waiter still
        stops after ``max_wait`` on its own clock (NT-402). Nothing when this process does not hold the lock."""
        if self.held:
            try:
                os.utime(self.path, None)
            except OSError:
                logger.debug("could not touch the census lock %s", self.path, exc_info=True)

    def __exit__(self, *exc) -> None:
        if self.held:
            try:
                self.path.unlink()
            except OSError:
                logger.debug("could not remove the census lock %s", self.path, exc_info=True)
            self.held = False


def _run_planned(jobs: Sequence[Tuple[str, str, Path, List[str]]], env: Mapping[str, str], timeout: float,
                 waves: Optional[Sequence[Sequence[int]]], *,
                 heartbeat: Optional[Callable[[], None]] = None) -> List[Dict[str, Any]]:
    """NT-440: :func:`_run_jobs` for every job side by side (``waves`` None), or wave after wave (each a list of job
    indices; the next starts when the last has ended). Each wave has its own deadline of ``timeout``, which its jobs
    share (NT-402): one deadline for all the waves timed out jobs exactly when memory is short and the waves ran one
    after another (qa-deep of NT-440: three waves took 833 s of a 900 s deadline under load), and a timeout is a
    blocking ``census_error``, never retried. So a call with w waves ends within about w times ``timeout``.
    ``heartbeat`` is called before each wave (the census lock's holder marks its progress, :meth:`_CensusLock.touch`).
    The outcomes are in the order of ``jobs``."""
    if waves is None:
        if heartbeat is not None:
            heartbeat()
        return _run_jobs(jobs, env, timeout)
    outcomes: List[Optional[Dict[str, Any]]] = [None] * len(jobs)
    for wave in waves:
        if heartbeat is not None:
            heartbeat()
        deadline = time.monotonic() + float(timeout)       # this wave's own
        for i, outcome in zip(wave, _run_jobs([jobs[i] for i in wave], env, timeout, deadline=deadline)):
            outcomes[i] = outcome
    return [o for o in outcomes if o is not None]


def _run_jobs(jobs: Sequence[Tuple[str, str, Path, List[str]]], env: Mapping[str, str],
              timeout: float, *, deadline: Optional[float] = None) -> List[Dict[str, Any]]:
    """Start every job's subprocess side by side, wait for each, and return one outcome per job: ``data`` (its JSON
    output, or None when it failed), ``text`` (why it failed) and ``machine`` (whether the machine failed it,
    :func:`is_infrastructure_failure`; a knob census whose output holds an ``infrastructure_error`` finding counts as
    failed for the machine). Such an output also gives ``partial``: its other findings, the knobs that did finish
    (NT-399), which :func:`_run_census` keeps beside the machine's failure.

    NT-402: the children write UTF-8 (``PYTHONIOENCODING``, :func:`_run_census`), so their output is decoded as UTF-8,
    an undecodable byte replaced: decoded with the locale's code page (cp1251 here) the Russian text of a memory
    failure ("Файл подкачки слишком мал") never matched its marker, and a byte that code page lacks (0x98) raised in
    the reader thread and lost the whole text. ``timeout`` bounds the whole call, all jobs together (they run side by
    side): one deadline from the start, so that a call with k hung jobs ends after about ``timeout``, not k times it
    (the census lock's staleness, :func:`run_census`, assumes a holder's attempt ends within it). ``deadline`` (a
    ``time.monotonic()`` value) gives that deadline instead: the waves of one call share it (NT-440,
    :func:`_run_planned`)."""
    started = []
    deadline = time.monotonic() + float(timeout) if deadline is None else float(deadline)
    for _label, _where, out, cmd in jobs:
        Path(out).unlink(missing_ok=True)       # a retry never reads the output of the failed attempt
        try:
            started.append(subprocess.Popen(cmd, env=dict(env), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                            text=True, encoding="utf-8", errors="replace"))
        except (OSError, MemoryError) as exc:  # Windows cannot even start it (WinError 1455: the paging file)
            started.append(exc)
    outcomes = []
    for (_label, _where, out, _cmd), proc in zip(jobs, started):
        if isinstance(proc, BaseException):
            text = f"could not start: {type(proc).__name__}: {proc}"
            outcomes.append({"data": None, "text": text, "machine": is_infrastructure_exception(proc)})
            continue
        try:
            # at least a second: a job that ended before the deadline still has its output pipes read to the end
            stdout, stderr = proc.communicate(timeout=max(deadline - time.monotonic(), 1.0))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            outcomes.append({"data": None, "text": f"timed out after {timeout:g} s", "machine": False})
            continue
        if proc.returncode != 0 or not Path(out).exists():
            output = stderr or stdout or ""
            outcomes.append({"data": None, "text": f"exited {proc.returncode}: {output[-600:]}",
                             "machine": is_infrastructure_failure(proc.returncode, f"{stderr or ''}\n{stdout or ''}")})
            continue
        data = json.loads(Path(out).read_text(encoding="utf-8"))
        machine = [f for f in data.get("findings") or [] if f.get("kind") == INFRA_KIND]
        if machine:
            rest = [f for f in data.get("findings") or [] if f.get("kind") != INFRA_KIND]
            outcomes.append({"data": None, "machine": True, "partial": rest,
                             "text": "; ".join(f"[{f.get('field')}] {f.get('message')}" for f in machine)})
        else:
            outcomes.append({"data": data, "text": "", "machine": False})
    return outcomes


def run_census(cfg: Config, *, fields: Optional[Sequence[str]] = None, use_cache: bool = True,
               timeout: float = 900.0, workers: Optional[int] = None, maths: bool = True,
               calibrated: bool = True) -> Dict[str, Any]:
    """The knob census of ``cfg`` from the cache, or computed in CPU subprocesses (nothing is built in this
    process): the knobs are split over ``workers`` subprocesses that run side by side, and the parts are merged.
    Unless ``fields`` restricts the knobs or ``maths`` is False, two more subprocesses measure the mathematics at
    initialisation (NT-326, ``training/preflight_maths.py``) and their judgement joins the findings. ``calibrated``:
    whether the run calibrates its loss weights before training (``train_and_evaluate(calibrate=...)``): the maths
    measure the weights the first training step uses, so they apply the calibration pass (and ``ABLATE_LAMBDAS``)
    first.

    The two parts are cached apart (NT-338): the maths under :func:`maths_key`, the exact values; the knob census
    twice: every result under :func:`census_exact_key` (this configuration's own, findings included), and a result
    without any finding also under :func:`census_key`, which configurations that differ only in continuous knob
    values share (``shared_from`` then lists the values it was computed on). A configuration is served its own result
    first, else a shared one, else it is computed: so a finding computed for one configuration never reaches another
    (qa-deep of NT-338 saw a false finding of a small-weight trial block the reference config that followed it), and
    a configuration computed once always gets its own findings back. Only a missing part is computed. The result
    carries ``key``, ``exact_key`` and ``maths_key``, ``cached`` (True when nothing was computed), ``cached_parts`` and
    ``wall_seconds`` (this call's own cost).

    NT-365 and NT-381, the machine and the shards:

    * A subprocess that fails for the machine (:func:`is_infrastructure_failure`: a DLL load failure, an exit code
      3221225477 or 3221225725, ``ResourceExhaustedError`` or ``_ArrayMemoryError`` / ``MemoryError``, also inside a
      knob) is retried once after ``NT_PREFLIGHT_RETRY_WAIT`` seconds (default :data:`RETRY_WAIT_S`); only the
      failed subprocesses run again. If it fails again, the result has ``status: "infrastructure_error"``, its
      findings have kind ``infrastructure_error`` (the machine, not the config) and :func:`gate` says so.
    * A failed census is never cached, and an entry that holds a ``census_error`` or ``infrastructure_error`` is
      never served (:func:`servable`).
    * With the cache on, a census that must be computed is computed under a lock file of its key in the cache folder
      (:class:`_CensusLock`): another process that needs the same key (a screen's other shard) waits for it and then
      reads the cache, so one census per key runs at a time. ``waited_for_lock`` is True on the waiter's result. The
      wait is bounded (NT-402): each wave of a holder's subprocesses ends within its own ``timeout`` (one wave unless
      memory is short, NT-440) and the holder touches its lock before each wave, so a live holder's lock does not go
      stale by its age; a waiter that has waited ``stale_after`` on its own clock computes without the lock
      (``lock_wait_expired``), also when the holder's waves still run."""
    if os.environ.get(CENSUS_ENV, "").lower() == "skip":
        return {"status": "skipped", "reason": f"{CENSUS_ENV}=skip", "findings": [], "fields": {}, "cached": False,
                "wall_seconds": 0.0}
    kw = dict(fields=fields, use_cache=use_cache, timeout=timeout, workers=workers, maths=maths, calibrated=calibrated)
    if not use_cache:
        return _run_census(cfg, **kw)
    t0 = time.perf_counter()
    want_maths = fields is None and maths
    key = census_key(cfg, fields)
    mkey = maths_key(cfg, calibrated=calibrated) if want_maths else None
    cache = _cache_dir()
    knobs_entry, maths_entry = _lookup(cache, cfg, fields, mkey)
    if knobs_entry is not None and (mkey is None or maths_entry is not None):
        return _run_census(cfg, **kw)                       # all cached: no lock
    lock_key = key if knobs_entry is None else mkey
    # a holder touches its lock before each wave of its subprocesses (NT-440), and a wave ends within its own deadline
    # of `timeout` (_run_planned); so a live holder's lock is never older than one wave, the retry wait and the next
    # wave, well within this; the 120 s cover the process starts and the cache writes
    stale_after = 2 * float(timeout) + _retry_wait() + 120.0
    with _CensusLock(cache / f"{lock_key}.lock", stale_after) as lock:
        # it reads the cache again: the holder may have filled it
        res = _run_census(cfg, **kw, heartbeat=lock.touch)
    if lock.waited:
        res["waited_for_lock"] = True
        res["wall_seconds"] = round(time.perf_counter() - t0, 3)
    if lock.expired:     # NT-402: waited stale_after on a holder that still ran, then computed without the lock
        res["lock_wait_expired"] = True
    return res


def _lookup(cache: Path, cfg: Config, fields: Optional[Sequence[str]],
            mkey: Optional[str]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """The servable cached knob census of ``cfg`` (its own, else a shared one without any finding) and maths entry."""
    knobs_entry = _cache_read(cache / f"{census_exact_key(cfg, fields)}.json")   # this configuration's own result
    if not servable(knobs_entry):
        knobs_entry = None
        shared = _cache_read(cache / f"{census_key(cfg, fields)}.json")
        if shared is not None and not shared.get("findings"):   # never a finding computed for another config
            knobs_entry = shared
    maths_entry = _cache_read(cache / f"{mkey}.json") if mkey else None
    return knobs_entry, (maths_entry if servable(maths_entry) else None)


def _run_census(cfg: Config, *, fields: Optional[Sequence[str]], use_cache: bool, timeout: float,
                workers: Optional[int], maths: bool, calibrated: bool,
                heartbeat: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """:func:`run_census` without the lock (``heartbeat``: the lock holder's :meth:`_CensusLock.touch`, called before
    each wave of subprocesses)."""
    t0 = time.perf_counter()
    want_maths = fields is None and maths
    key, xkey = census_key(cfg, fields), census_exact_key(cfg, fields)
    mkey = maths_key(cfg, calibrated=calibrated) if want_maths else None
    cache = _cache_dir()
    knobs_entry, maths_entry = _lookup(cache, cfg, fields, mkey) if use_cache else (None, None)
    knobs_cached, maths_cached = knobs_entry is not None, maths_entry is not None
    thr = None
    maths_mismatch = None
    run_maths = False
    if want_maths and maths_entry is None:
        from neural_trade.training import preflight_maths as pm
        thr = pm.load_thresholds()
        if thr is not None and pm.thresholds_spec(thr) != pm.SPEC:     # never a silent pass: it blocks
            maths_mismatch = Finding(
                "census_error", "(maths)", f"the mathematics checks were not run: the thresholds file "
                f"{pm.THRESHOLDS_PATH.name} was calibrated on measurement spec {pm.thresholds_spec(thr)} and the "
                f"measurement is spec {pm.SPEC} (training/preflight_maths.py SPEC), so its numbers do not apply")
        else:
            run_maths = True
    retried = False
    side: Optional[Dict[str, Any]] = None
    if knobs_entry is None or run_maths:
        # NT-440: how many subprocesses run side by side, by the free commit charge unless the shards were set by hand
        maths_names = ["terms units gradient", "overfit"] if run_maths else []
        asked = f"the caller asked for {workers} knob shard(s)" if workers else _workers_asked()
        side = side_by_side_plan(workers or _workers(), maths_names, knobs_entry is None, asked)
        k = max(1, side["knob_shards"])
        with tempfile.TemporaryDirectory(prefix="nt_preflight_") as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(json.dumps(cfg.to_dict(), default=str), encoding="utf-8")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="2", PYTHONIOENCODING="utf-8")
            src_root = str(Path(__file__).resolve().parents[2])
            env["PYTHONPATH"] = src_root + os.pathsep + env.get("PYTHONPATH", "")
            # (label, the field a failure is reported under, out path, command): every subprocess is named, so a
            # failure says which one failed
            jobs = []
            # NT-326: the mathematics at initialisation, in two more CPU subprocesses side by side with the knob shards
            if run_maths:
                steps = int((thr or {}).get("overfit", {}).get("steps", pm.DEFAULT_STEPS))
                for name, part, extra in (("a", ["terms", "units", "gradient"], []),
                                          ("b", ["overfit"], ["--steps", str(steps)])):
                    out = Path(tmp) / f"maths_{name}.json"
                    cmd = [sys.executable, "-m", "neural_trade.training.preflight", "--maths-json", str(cfg_path),
                           str(out), "--parts", *part] + extra + ([] if calibrated else ["--uncalibrated"])
                    jobs.append((f"maths subprocess ({', '.join(part)})", f"(maths: {' '.join(part)})", out, cmd))
            if knobs_entry is None:
                for i in range(k):
                    out = Path(tmp) / f"census_{i}.json"
                    cmd = [sys.executable, "-m", "neural_trade.training.preflight", "--census-json", str(cfg_path),
                           str(out), "--shard", str(i), str(k)] + (["--fields", *fields] if fields else [])
                    jobs.append((f"knob census shard {i + 1} of {k}", "(census)", out, cmd))
            sizes = [MATHS_COMMIT_GB[n] for n in maths_names] + [_shard_commit_gb(k)] * (len(jobs) - len(maths_names))
            waves = side["waves"]
            if waves is not None:      # the record names the subprocesses of each wave
                side["waves"] = [[jobs[i][0] for i in wave] for wave in waves]
                logger.warning("preflight: %s", side["reason"])
            outcomes = _run_planned(jobs, env, timeout, waves, heartbeat=heartbeat)
            # NT-365: a job the machine failed runs once more, after a short wait; the others keep their result
            again = [j for j, o in zip(jobs, outcomes) if o["machine"]]
            retried = bool(again)
            if again:
                wait = _retry_wait()
                logger.warning("preflight: %d census subprocess(es) failed for the machine (memory), not the config; "
                               "retrying once in %g s: %s", len(again), wait, "; ".join(j[0] for j in again))
                time.sleep(wait)
                again_waves, side["retry"] = _retry_waves([s for j, s in zip(jobs, sizes) if j in again], asked)
                redo = dict(zip((j[0] for j in again),
                                _run_planned(again, env, timeout, again_waves, heartbeat=heartbeat)))
                outcomes = [redo.get(j[0], o) for j, o in zip(jobs, outcomes)]
            maths_parts = [o["data"] for j, o in zip(jobs, outcomes) if o["data"] is not None and j[1] != "(census)"]
            parts = [o["data"] for j, o in zip(jobs, outcomes) if o["data"] is not None and j[1] == "(census)"]
            failures = [(j[0], j[1], o["text"], o["machine"]) for j, o in zip(jobs, outcomes) if o["data"] is None]
            # NT-399: the findings of a knob shard that finished some knobs before the machine stopped one
            partials = [f for j, o in zip(jobs, outcomes) if o["data"] is None and j[1] == "(census)"
                        for f in o.get("partial") or []]
            maths_failed = any(o["data"] is None for j, o in zip(jobs, outcomes) if j[1] != "(census)")
        if failures:
            machine = [f for f in failures if f[3]]
            status = "infrastructure_error" if len(machine) == len(failures) else "error"
            # NT-399: what the checks that finished found stays beside the failure (nothing is cached): a real
            # finding next to the machine's failure still blocks as a finding, and gate counts the two apart
            kept = list(knobs_entry.get("findings", [])) if knobs_entry is not None else (
                [f for part in parts for f in part.get("findings", [])] + partials)
            if maths_mismatch is not None:
                kept.append(maths_mismatch.to_dict())
            if maths_entry is not None:
                kept += list(maths_entry.get("findings", []))
            elif maths_parts and not maths_failed:
                if thr is None:
                    kept.append(Finding("census_error", "(maths)", f"the thresholds file {pm.THRESHOLDS_PATH.name} "
                                        f"is missing, so the mathematics checks cannot be judged").to_dict())
                else:
                    kept += [f.to_dict() for f in pm.judge(pm.merge(*maths_parts), thr,
                                                           Config.from_dict(cfg.to_dict()))]
            findings = list(kept)
            for label, where, text, is_machine in failures:
                if is_machine:
                    findings.append(Finding(
                        INFRA_KIND, where, f"the preflight's {label} failed for the machine (memory), not because of "
                        f"the config, {'twice: once and on its retry' if retried else 'once'}: {text[-400:]}",
                        detail={"infrastructure": True, "retried": retried}).to_dict())
                else:
                    findings.append(Finding("census_error", where, f"the preflight's {label} failed: {text[-400:]}")
                                    .to_dict())
            return {"status": status,
                    "reason": ("the machine, not the config: " if status == "infrastructure_error" else "")
                    + "preflight subprocess failed: " + " | ".join(f"{lb}: {tx}" for lb, _w, tx, _m in failures),
                    "findings": findings, "retried": retried, "kept_findings": len(kept),
                    "fields": {}, "cached": False, "key": key, "exact_key": xkey, "maths_key": mkey,
                    "side_by_side": side, "wall_seconds": round(time.perf_counter() - t0, 3)}
        if knobs_entry is None:
            knobs_entry = dict(parts[0])
            knobs_entry["fields"] = {n: row for part in parts for n, row in part["fields"].items()}
            knobs_entry["findings"] = [f for part in parts for f in part["findings"]]
            knobs_entry["knobs"] = sum(part["knobs"] for part in parts)
            knobs_entry["used_fields"] = sorted({n for part in parts for n in part.get("used_fields", [])})
            knobs_entry["seconds"] = max(part["seconds"] for part in parts)
            knobs_entry["workers"] = k
            knobs_entry["key"] = key
            # the values it was computed on: a configuration that shares the entry says where it differs
            knobs_entry["continuous_values"] = {n: getattr(cfg, n) for n in continuous_knobs()}
            _cache_write(cache / f"{xkey}.json", knobs_entry)          # this configuration's own result
            if not knobs_entry["findings"]:                            # shared only without any finding
                _cache_write(cache / f"{key}.json", knobs_entry)
        if maths_parts:
            meas = pm.merge(*maths_parts)
            if thr is None:
                maths_findings = [Finding(
                    "census_error", "(maths)", f"the thresholds file {pm.THRESHOLDS_PATH.name} is missing, so the "
                    f"mathematics checks cannot be judged").to_dict()]
                maths_entry = {"maths": meas, "findings": maths_findings}   # not cached: nothing was judged
            else:
                meas["thresholds_sha256"] = thr["sha256"]
                maths_entry = {"maths": meas, "key": mkey,
                               "findings": [f.to_dict() for f in pm.judge(meas, thr, Config.from_dict(cfg.to_dict()))]}
                _cache_write(cache / f"{mkey}.json", maths_entry)
    res = dict(knobs_entry)
    res.pop("continuous_values", None)
    res["findings"] = list(knobs_entry.get("findings", []))
    if maths_mismatch is not None:
        res["findings"].append(maths_mismatch.to_dict())
    if maths_entry is not None:
        res["findings"] += list(maths_entry.get("findings", []))
        res["maths"] = maths_entry["maths"]
    cached_parts = {"knobs": knobs_cached}
    if want_maths:
        cached_parts["maths"] = maths_cached
    shared = shared_from(knobs_entry, cfg)
    res.update(status="done", key=key, exact_key=xkey, maths_key=mkey, cached=all(cached_parts.values()),
               cached_parts=cached_parts, wall_seconds=round(time.perf_counter() - t0, 3))
    if shared:
        res["shared_from"] = shared
    if retried:     # NT-365: a subprocess failed for the machine and passed on its retry
        res["retried"] = True
    if side is not None:    # NT-440: how many of its subprocesses ran side by side, and why
        res["side_by_side"] = side
    return res


# ------------------------------------------------------------------------------------ the LR band (NT-329, NT-404)
#: the frozen band file the check reads (NT-404 point 3): ``configs/lr_bands_v2.yaml``, the v3 rule's file
#: (runs/experiments/lr_range_v3/SPEC.md sections 5-6), written once from the measurement by ``python -m
#: neural_trade.experiments.lr_range band --rule v3`` and committed alone (D-064). Until it exists the check notes
#: "no LR band measured yet". ``configs/lr_bands_v1.yaml`` (v2's rule) stays the placeholder D-086 restored; a
#: version-1 file is still read by v2's rule.
LR_BANDS_PATH = Path(__file__).resolve().parents[3] / "configs" / "lr_bands_v2.yaml"
#: set to a band file to read instead (the test suite reads a fixed placeholder, tests/conftest.py)
LR_BANDS_ENV = "NT_LR_BANDS"
#: the band file formats the check reads: version 1 by lr_range_v2's rule (the edges ``lower`` and ``upper``),
#: version 2 by lr_range_v3's (``lower_edge_bound``, ``upper_edge_bound`` and the file's ``rule`` block)
LR_BANDS_V2_RULE_VERSION, LR_BANDS_V3_RULE_VERSION = 1, 2
LR_BANDS_V3_SPEC = "runs/experiments/lr_range_v3/SPEC.md"
#: the float tolerance of the v3 rule, in grid steps: a distance warns only when it exceeds the margin by more than
#: this. ``steps(a, b) = steps_per_decade x log10(a / b)`` is exact to a few 1e-15 steps, so an LR exactly at the
#: margin never warns through rounding; 1e-9 is seven orders of magnitude below 0.02 steps (the distance by which 5e-3
#: misses a grid point), so a real distance just beyond the margin is never hidden.
LR_BAND_STEPS_TOL = 1e-9
#: Config fields left out of a configuration's LR-band identity (the SPEC's list, section 5): they do not change the
#: optimisation problem at the first step (run control, the data layout and source, observers, serving calibration),
#: or they are the two quantities the check compares. The ``paths`` group is left out as well.
LR_BAND_EXCLUDED = frozenset({
    "SEED", "EPOCHS", "EARLY", "PATIENCE", "SHUFFLE_BUFFER", "TRAIN_METRICS_EVERY", "CALLBACKS",
    "LR_SCHEDULE_BOTH_OPTIMIZERS", "EPOCH_SELECT_METRIC",
    "CSV_PATH", "SYMBOL", "QUOTE_CURRENCY", "FEE_BPS", "HALF_SPREAD_BPS", "SLIPPAGE_BPS", "WINDOW_STEP",
    "MAX_SEQUENCE_COUNT", "VAL_FRACTION", "CAL_FRACTION", "N_FOLDS", "GAP_POLICY", "FOLD_LAYOUT", "TRAIN_MINUTES",
    "VAL_MINUTES", "CAL_MINUTES", "TEST_MINUTES", "FOLD_STARTS", "FOLD_SPACING_DAYS", "FOLD_INDEX", "DATA_END",
    "DATA_END_PROTECTED_DAYS",
    "PROBE_GRADIENTS", "PROBE_EVERY", "PREFLIGHT", "MONITOR_MODE", "MONITOR_THRESHOLDS", "SEEDED_STOCHASTIC_LAYERS",
    "DETERMINISTIC_GRU", "METRICS", "STEP_METRICS", "VISUALIZATION", "DELTA_SHRINKAGE", "CONFORMAL_SCALE",
    "LR", "INDICATOR_LR_MULT",
    # added after the SPEC (classified as tests/test_lr_band_identity.py asks): serving calibration, fitted after
    # training (NT-438)
    "VARIANCE_CALIBRATION",
})
#: Config fields left out of the LR-band identity while they hold the value given here (NT-407): the value at which
#: the field leaves the network as it was before the field existed (its old behaviour). A field added after a band was
#: measured, at that value, therefore keeps the band's identity, and the same field at any other value changes it.
#: A new field whose default keeps today's behaviour gets a row here with that default when it is added
#: (``tests/test_lr_band_identity.py`` fails until every field added after NT-407 is classified). A value here is never
#: changed afterwards: when the field's default changes, its old value stays here and goes to
#: ``core.config.STORED_CONFIG_FILL`` as well (the test checks that the two agree).
LR_BAND_OLD_VALUES: Dict[str, Any] = {
    "INDICATOR_RATIO_FLOOR": 0.0,            # NT-369: 0 is off, the graph without the ratio floor
    "WINDOW_NORMALIZER": "window_relative",  # the default normaliser; NT-107 added the window_sigma choice beside it
    "HD_LOCAL_VOL": "level_std",             # NT-135: the HD term's level std, as before the step_std choice
    "VAC_OVERFLOW_FORM": "overflow",         # NT-126: the overflow head and term, as before the signal_energy choice
    "UNSIGNED_TARGETS": [],                  # NT-320: empty is off, no unsigned head (the network as it was)
    "LAMBDA_UNSIGNED": 1.0,                  # NT-320: its default; it weighs a term that exists only with the head
    "INDICATOR_WARMUP": "off",               # NT-392: off, the zero-started states as they were
    "INDICATOR_VOLUME_FLOOR": 0.0,           # NT-394: 0 is off, the graph without the volume floor
    "INDICATOR_NORMALIZE": False,            # NT-136: off, the channels in their own units
}


def _at_old_value(name: str, value: Any) -> bool:
    """True when the field ``name`` holds its :data:`LR_BAND_OLD_VALUES` value: a number by its value (``0`` and
    ``0.0`` are one value; a bool never equals a number), anything else by equality."""
    if name not in LR_BAND_OLD_VALUES:
        return False
    old = LR_BAND_OLD_VALUES[name]
    if isinstance(old, bool) or isinstance(value, bool):
        return isinstance(old, bool) and isinstance(value, bool) and old == value
    if isinstance(old, (int, float)) and isinstance(value, (int, float)):
        return float(value) == float(old)
    return value == old


def lr_band_identity(config) -> str:
    """The identity of a configuration for the LR band (SPEC section 5): a hash of every Config field except the
    ``paths`` group, :data:`LR_BAND_EXCLUDED`, and the fields of :data:`LR_BAND_OLD_VALUES` while they hold their old
    value (NT-407). A band measured on the screen layout therefore applies to the same configuration on any layout,
    and a field added later at its old-behaviour value keeps the identity; any other difference (the batch size, a
    loss weight, the architecture, the optimizer, a table field at another value) is another identity, which has no
    band until it is measured. ``config``: a Config or its ``to_dict()``."""
    values = config if isinstance(config, Mapping) else config.to_dict()
    specs = Config.field_specs()
    kept = {k: v for k, v in values.items()
            if k in specs and specs[k].group != "paths" and k not in LR_BAND_EXCLUDED and not _at_old_value(k, v)}
    return hashlib.sha256(json.dumps(kept, sort_keys=True, default=str).encode()).hexdigest()[:16]


def lr_bands_path() -> Path:
    env = os.environ.get(LR_BANDS_ENV)
    return Path(env) if env else LR_BANDS_PATH


def _fmt_lr(value: float) -> str:
    return f"{value:.3g}"


def _real(x: Any) -> bool:
    """A finite int or float, not a bool."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _version_is(value: Any, version: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value == version


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def check_lr_band(requested: Mapping[str, Any], *, path=None) -> Tuple[Dict[str, Any], List[Finding]]:
    """The LR-band check (NT-329, D-074 point 3; NT-404 point 3): the configured main LR (``LR``) and indicator LR
    (``LR x INDICATOR_LR_MULT``; not compared under ``FREEZE_INDICATOR_PERIODS``) against the band the frozen band file
    holds for this configuration's identity. Returns ``(record, findings)``. The file is ``configs/lr_bands_v2.yaml``
    (:data:`LR_BANDS_PATH`; ``NT_LR_BANDS`` overrides it), read by its ``version``:

    - **version 2** (``band --rule v3``): lr_range_v3 SPEC section 5's rule, with the numbers of the file's ``rule``
      block (:func:`_check_lr_band_v3`). With ``steps(a, b) = steps_per_decade x log10(a / b)``, the distance in grid
      steps, the LR is "too low" when the lower-edge bound ``L*`` is not null and ``steps(L*, LR) > margin_steps``, and
      "too high" when the upper-edge bound ``U*`` is not null and ``steps(LR, U*) > margin_steps``: a warning then means
      that at least n - j + 1 of the n range tests put the edge more than ``margin_steps`` grid steps beyond the LR. The
      comparison is made at full float precision on the file's values, with a tolerance of :data:`LR_BAND_STEPS_TOL`
      steps (so a distance of exactly the margin, 1.5 steps, does not warn); a null bound never warns. The record lists
      every comparison (both sides of both groups), with its bound and its signed distance, also when nothing fires;
    - **version 1** (``band``, lr_range_v2's rule, as before NT-404): an LR below the band's ``lower`` edge or above
      its ``upper`` edge;
    - **any other version** of a measured file: a ``warning`` that the file could not be used, as for a version-2 file
      whose rule block or bounds are malformed.

    A missing file or a placeholder (any version) is the ``note`` "no LR band measured yet"; no entry for this
    identity is a ``note``; an unreadable file is a ``warning``. Never a violation: the check never blocks. No
    TensorFlow, no subprocess: it reads one small YAML file."""
    import yaml

    p = Path(path) if path is not None else lr_bands_path()
    ident = lr_band_identity(requested)
    rec: Dict[str, Any] = {"file": p.name, "identity": ident, "status": None, "entry": None, "comparisons": []}
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else None
    except (OSError, ValueError, yaml.YAMLError) as exc:
        rec["status"] = "unreadable"
        return rec, [Finding("lr_band", "LR", f"the LR band file {p.name} could not be read ({exc!r}), so the "
                             f"configured learning rates are not checked against a band (NT-329)", level="warning")]
    bands = (doc.get("bands") or []) if isinstance(doc, Mapping) else []
    if not isinstance(doc, Mapping) or doc.get("status") != "measured" or not bands:
        rec["status"] = "no_band_measured"
        return rec, [Finding("lr_band", "LR", f"no LR band measured yet ({p.name} is "
                             f"{'a placeholder' if p.exists() else 'missing'}; NT-329's range test writes it), so the "
                             f"configured learning rates are not checked against a band", level="note")]
    version = doc.get("version")
    if _version_is(version, LR_BANDS_V3_RULE_VERSION):
        return _check_lr_band_v3(requested, doc, bands, p, rec)
    if not _version_is(version, LR_BANDS_V2_RULE_VERSION):
        return _unusable(rec, p, version, f"its version {version!r} is not one this check reads (1: lr_range_v2's "
                                          f"rule; 2: lr_range_v3's)")
    entry = next((b for b in bands if isinstance(b, Mapping) and b.get("identity") == ident), None)
    if entry is None:
        rec["status"] = "no_band_for_configuration"
        return rec, [Finding("lr_band", "LR", f"no LR band measured for this configuration (identity {ident}; "
                             f"{p.name} holds {len(bands)} other one(s)): run `neural-trade lr-range` on it to measure "
                             f"one (runs/experiments/lr_range_v2/SPEC.md)", level="note")]
    rec.update(status="checked", entry=str(entry.get("label") or ident))
    lr = float(requested.get("LR", 0.0))
    checks = [("main", "LR", "the main LR (LR)", lr)]
    if not bool(requested.get("FREEZE_INDICATOR_PERIODS", False)):
        checks.append(("indicator", "LR x INDICATOR_LR_MULT", "the indicator LR (LR x INDICATOR_LR_MULT)",
                       lr * float(requested.get("INDICATOR_LR_MULT", 1.0))))
    findings: List[Finding] = []
    for group, field_name, what, value in checks:
        band = entry.get(group) or {}
        lo, hi = band.get("lower"), band.get("upper")
        comp: Dict[str, Any] = {"group": group, "value": value, "lower": lo, "upper": hi,
                                "lower_censored": bool(band.get("lower_censored", False)),
                                "upper_censored": bool(band.get("upper_censored", False))}
        side = None
        if lo is not None and value < float(lo):
            side, factor = "below", float(lo) / value
        elif hi is not None and value > float(hi):
            side, factor = "above", value / float(hi)
        comp["position"] = side or "inside"
        if side:
            comp["factor"] = round(factor, 4)
            edges = f"[{_fmt_lr(lo) if lo is not None else '-'}, {_fmt_lr(hi) if hi is not None else 'open'}]"
            reason = ("the run may barely move these weights" if side == "below" else
                      "the range test's loss diverged not far above it")
            findings.append(Finding(
                "lr_band", field_name, f"{what} = {_fmt_lr(value)} lies {side} its band {edges}, by a factor of "
                f"{factor:.3g} ({reason}; band '{rec['entry']}' in {p.name}, runs/experiments/lr_range_v2/SPEC.md)",
                level="warning", detail=comp.copy()))
        rec["comparisons"].append(comp)
    return rec, findings


def _unusable(rec: Dict[str, Any], p: Path, version: Any, problem: str) -> Tuple[Dict[str, Any], List[Finding]]:
    """A measured band file the check cannot apply: a ``warning``, never a violation."""
    rec.update(status="unusable", version=version, reason=problem)
    return rec, [Finding("lr_band", "LR", f"the LR band file {p.name} could not be used: {problem}; so the configured "
                         f"learning rates are not checked against a band (NT-404)", level="warning")]


def _v3_rule_problem(rule: Any) -> Optional[str]:
    """What makes a version-2 file's ``rule`` block unusable (lr_range_v3 SPEC section 6), or None."""
    if not isinstance(rule, Mapping):
        return "it has no rule block"
    if rule.get("kind") != "order_statistic":
        return f"its rule kind {rule.get('kind')!r} is not order_statistic"
    margin, spd = rule.get("margin_steps"), rule.get("steps_per_decade")
    if not (_real(margin) and float(margin) >= 0):
        return f"its rule's margin_steps {margin!r} is not a finite number >= 0"
    if not (_real(spd) and float(spd) > 0):
        return f"its rule's steps_per_decade {spd!r} is not a finite number > 0"
    return None


def _v3_block_problem(entry: Mapping[str, Any], group: str) -> Optional[str]:
    """What makes a version-2 entry's group block unusable, or None. A missing block has no bound. A bound is null or
    a positive finite number; with a bound, ``j`` is a whole number of at least 1 and at most n."""
    block = entry.get(group)
    if block is None:
        return None
    if not isinstance(block, Mapping):
        return f"its {group} block is not a mapping"
    bounds = [block.get("lower_edge_bound"), block.get("upper_edge_bound")]
    for key, x in zip(("lower_edge_bound", "upper_edge_bound"), bounds):
        if x is not None and not (_real(x) and float(x) > 0):
            return f"its {group} {key} {x!r} is neither null nor a positive finite number"
    if any(x is not None for x in bounds):
        n, j = _v3_n(entry, block), block.get("j")
        if not (isinstance(j, int) and not isinstance(j, bool) and n is not None and 1 <= j <= n):
            return f"its {group} block has a bound with j {j!r} of n {n!r} tests"
    return None


def _v3_n(entry: Mapping[str, Any], block: Mapping[str, Any]) -> Optional[int]:
    """The number of tests behind a group's bounds: its ``tests`` records (``j`` is computed from them), else the
    entry's ``n_tests``."""
    tests = block.get("tests")
    if isinstance(tests, list):
        return len(tests)
    n = entry.get("n_tests")
    return n if isinstance(n, int) and not isinstance(n, bool) else None


def _check_lr_band_v3(requested: Mapping[str, Any], doc: Mapping[str, Any], bands: Sequence[Any], p: Path,
                      rec: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Finding]]:
    """NT-404 point 3: a measured version-2 band file under lr_range_v3 SPEC section 5's rule (see
    :func:`check_lr_band`). Each group gives two comparisons, ``lower`` (too low: ``steps = steps(L*, LR)``) and
    ``upper`` (too high: ``steps = steps(LR, U*)``): ``steps`` is the signed distance in grid steps, positive when the
    LR lies beyond the bound (below ``L*``, above ``U*``), null with a null bound; ``fires`` when it exceeds the margin
    by more than :data:`LR_BAND_STEPS_TOL`; ``factor`` ``L*/LR`` or ``LR/U*``; with the bound's step index, the
    median of v2's rule (for reading only), n, j and the level."""
    version = doc.get("version")
    rule = doc.get("rule")
    problem = _v3_rule_problem(rule)
    if problem:
        return _unusable(rec, p, version, problem)
    margin, spd = float(rule["margin_steps"]), float(rule["steps_per_decade"])
    spec = str(doc.get("spec") or LR_BANDS_V3_SPEC)
    rec.update(version=version, spec=spec, rule={key: rule.get(key) for key in ("kind", "alpha", "margin_steps",
                                                                                "steps_per_decade")})
    ident = rec["identity"]
    entry = next((b for b in bands if isinstance(b, Mapping) and b.get("identity") == ident), None)
    if entry is None:
        rec["status"] = "no_band_for_configuration"
        return rec, [Finding("lr_band", "LR", f"no LR band measured for this configuration (identity {ident}; "
                             f"{p.name} holds {len(bands)} other one(s)): run `neural-trade lr-range` on it to measure "
                             f"one ({spec})", level="note")]
    lr = float(requested.get("LR", 0.0))
    checks = [("main", "LR", "the main LR (LR)", lr)]
    if not bool(requested.get("FREEZE_INDICATOR_PERIODS", False)):
        checks.append(("indicator", "LR x INDICATOR_LR_MULT", "the indicator LR (LR x INDICATOR_LR_MULT)",
                       lr * float(requested.get("INDICATOR_LR_MULT", 1.0))))
    for group, *_ in checks:
        problem = _v3_block_problem(entry, group)
        if problem:
            return _unusable(rec, p, version, problem)
    label = str(entry.get("label") or ident)
    rec.update(status="checked", entry=label)
    findings: List[Finding] = []
    for group, field_name, what, value in checks:
        block = entry.get(group) or {}
        for side in ("lower", "upper"):
            comp = _v3_comparison(group, field_name, side, value, block, _v3_n(entry, block), margin, spd)
            rec["comparisons"].append(comp)
            if comp["fires"]:
                findings.append(Finding("lr_band", field_name, _v3_message(what, comp, label, p.name, spec),
                                        level="warning", detail=comp.copy()))
    return rec, findings


def _v3_comparison(group: str, field_name: str, side: str, value: float, block: Mapping[str, Any],
                   n: Optional[int], margin: float, spd: float) -> Dict[str, Any]:
    """One side of one group under the v3 rule (lr_range_v3 SPEC section 5), at full float precision."""
    bound = block.get(f"{side}_edge_bound")
    comp: Dict[str, Any] = {"group": group, "field": field_name, "side": side, "value": value,
                            "bound": None if bound is None else float(bound), "bound_k": block.get(f"{side}_edge_bound_k"),
                            "steps": None, "margin_steps": margin, "fires": False, "factor": None,
                            "median": block.get(f"{side}_median"), "n": n, "j": block.get("j"),
                            "level": block.get("level")}
    if bound is None:
        return comp
    if not (math.isfinite(value) and value > 0):
        comp["reason"] = "the configured value is not a positive finite number"
        return comp
    # too low: steps(L*, LR); too high: steps(LR, U*); positive when the LR lies beyond the bound
    ratio = float(bound) / value if side == "lower" else value / float(bound)
    comp.update(steps=spd * math.log10(ratio), factor=ratio)
    comp["fires"] = comp["steps"] > margin + LR_BAND_STEPS_TOL
    return comp


def _v3_message(what: str, comp: Mapping[str, Any], label: str, file_name: str, spec: str) -> str:
    """The warning of one firing comparison (lr_range_v3 SPEC section 5's table): the value, the bound, the median
    for reading, the factor, n, j, and "at least n - j + 1 of n tests put the edge more than the margin beyond it"."""
    lower = comp["side"] == "lower"
    n, j, margin = comp["n"], comp["j"], comp["margin_steps"]
    median = comp["median"]
    where = (f"{comp['steps']:.2f} grid steps below the lower-edge bound L* = {_fmt_lr(comp['bound'])}" if lower else
             f"{comp['steps']:.2f} grid steps above the upper-edge bound U* = {_fmt_lr(comp['bound'])}")
    order = (f"L* is the {_ordinal(j)} smallest lower edge of the n = {n} tests, j = {j}" if lower else
             f"U* is the {_ordinal(j)} largest upper edge of the n = {n} tests, j = {j}")
    # the median is for reading only and is not validated: print it, never let it break the check
    median_text = "none" if median is None else (_fmt_lr(float(median)) if _real(median) else repr(median))
    if lower and comp["group"] == "indicator":
        reason = ("The periods may barely move at this LR. This evidence is weaker: it is measured at initialisation "
                  "with every network weight fixed, and it does not see the direction loss (lr_range_v3 SPEC section 9; "
                  "lr_range_v2 REPORT F5).")
    elif lower:
        reason = "The run may barely move these weights at this LR."
    else:
        reason = "The range tests' loss diverged not far above it."
    return (f"{what} = {_fmt_lr(comp['value'])} lies {where} of its band, by a factor of {comp['factor']:.3g} (the "
            f"margin is {margin:g} grid steps): at least {n - j + 1} of {n} tests put the edge more than {margin:g} grid "
            f"steps beyond it ({order}; the median {comp['side']} edge {median_text}, for reading only). {reason} "
            f"(band '{label}' in {file_name}, {spec} section 5)")


# ------------------------------------------------------------------------------------ the provenance of loaded weights
#: a weights file older than the preflight record beside it, by more than this, was not written by the training that
#: followed that preflight (the record is written before the first step, the weights during and after training)
_WEIGHTS_CLOCK_SLACK_S = 2.0


def _utc_seconds(stamp: Any) -> Optional[float]:
    """``created_utc`` (``%Y-%m-%dT%H:%M:%SZ``) as seconds since the epoch, or None."""
    try:
        return float(calendar.timegm(time.strptime(str(stamp), "%Y-%m-%dT%H:%M:%SZ")))
    except (TypeError, ValueError):
        return None


def weights_provenance(model_path: Any) -> Dict[str, Any]:
    """Where the weights of a run that trains nothing come from (NT-338): the preflight record of the run that trained
    them, ``preflight.json`` beside the weights file (a run directory holds both, ``RunContext``). Read before the
    load-only run writes its own record there. Returns ``weights``, ``record`` (the file read, or None), the trained
    run's ``mode``, ``passed`` and ``census`` status, and ``verdict``:

    * ``passed``: that run trained under ``PREFLIGHT: block``, passed, and its census was not skipped;
    * ``not_passed``: it ran with ``warn``, failed, or skipped its census;
    * ``unknown``: no weights file, no record beside it, an unreadable record, or weights older than the record (they
      were not written by the training that followed it).

    A record that is itself of a run that trained nothing passes on the provenance it recorded (``via``)."""
    path = Path(str(model_path)) if model_path else None
    out: Dict[str, Any] = {"weights": str(path) if path else None, "record": None}
    if path is None or not path.exists():
        return {**out, "verdict": "unknown", "reason": "the weights file does not exist"}
    rec_path = path.resolve().parent / "preflight.json"
    if not rec_path.exists():
        return {**out, "verdict": "unknown", "reason": f"no preflight.json beside the weights ({rec_path.parent}): the "
                f"run that trained them left no preflight record"}
    try:
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {**out, "record": str(rec_path), "verdict": "unknown", "reason": f"unreadable {rec_path} ({exc!r})"}
    out["record"] = str(rec_path)
    if rec.get("ran") is False:     # those weights were loaded there too: their provenance is the one recorded there
        inner = dict(rec.get("weights_preflight") or {})
        if not inner:
            return {**out, "verdict": "unknown", "reason": f"{rec_path} is of a run that trained nothing and does not "
                    f"say where its weights came from"}
        return {**inner, "weights": out["weights"], "via": str(rec_path)}
    created = _utc_seconds(rec.get("created_utc"))
    if created is not None and path.stat().st_mtime < created - _WEIGHTS_CLOCK_SLACK_S:
        return {**out, "verdict": "unknown", "created_utc": rec.get("created_utc"),
                "reason": f"the weights predate {rec_path} (created {rec.get('created_utc')}): they were not written by "
                          f"the training that followed that preflight"}
    census_status = (rec.get("census") or {}).get("status")
    out.update(mode=rec.get("mode"), passed=rec.get("passed"), census=census_status, created_utc=rec.get("created_utc"))
    problems = []
    if rec.get("mode") != "block":
        problems.append(f"it trained with PREFLIGHT: {rec.get('mode')}")
    if rec.get("passed") is not True:
        problems.append("its preflight did not pass")
    if census_status in (None, "skipped", "not run", "error"):
        problems.append(f"its census status is {census_status!r}")
    if problems:
        return {**out, "verdict": "not_passed", "reason": "; ".join(problems)}
    return {**out, "verdict": "passed", "reason": None}


# ------------------------------------------------------------------------------------ the gate
def gate(cfg: Config, requested: Mapping[str, Any], model, optimizers, *, run_context=None, callbacks=None,
         calib_lambdas: Optional[Mapping[str, Any]] = None, calibrated: bool = False,
         trains: bool = True, maths: bool = True, maths_skipped: Optional[str] = None) -> Dict[str, Any]:
    """The preflight hook of ``train_and_evaluate``: both checks, ``preflight.json``, and ``PreflightError`` in
    'block' mode (it carries the record). Returns the record (also what ``status.json`` carries, see
    :func:`record_in_status`). ``trains=False`` (existing weights are loaded and nothing trains): nothing is checked or
    blocked; the record says the preflight was not run and where the weights come from (:func:`weights_provenance`,
    ``weights_preflight``), which the comparator reads. ``maths=False`` leaves out the mathematics at initialisation
    (the screen, NT-338), and the record says why (``maths_skipped``)."""
    t0 = time.perf_counter()
    mode = str(getattr(cfg, "PREFLIGHT", "block"))
    if not trains:
        _WATCHED_CFGS.discard(id(cfg))
        # read before this record replaces a preflight.json beside the weights (a run directory holds both)
        provenance = weights_provenance(getattr(cfg, "MODEL_PATH", None))
        record = {"version": PREFLIGHT_VERSION, "mode": mode, "ran": False, "passed": None, "findings": [],
                  "reason": "no training: existing weights were loaded (MODEL_PATH exists and force is false)",
                  "census": {"status": "not run"}, "weights_preflight": provenance,
                  "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        _write_record(run_context, record)
        return record
    # the census is of the REQUESTED configuration; its maths judge the weights the first step uses (calibrated?)
    cen = run_census(Config.from_dict(requested), calibrated=bool(calibrated), maths=maths)
    eff = check_effective(requested, cfg, model, optimizers, callbacks=callbacks, calib_lambdas=calib_lambdas,
                          calibrated=calibrated, used_fields=cen.get("used_fields"))
    # NT-329: the configured learning rates against the frozen band of this configuration (warnings and notes only)
    band_rec, band_findings = check_lr_band(requested)
    findings = ([f.to_dict() for f in eff["findings"]] + list(cen.get("findings", []))
                + [f.to_dict() for f in band_findings])
    violations = [f for f in findings if f.get("level", "violation") == "violation"]
    advisory = [f for f in findings if f.get("level") == "warning"]
    record = {
        "version": PREFLIGHT_VERSION, "mode": mode, "ran": True, "passed": not violations, "seconds": None,
        "warnings": len(advisory),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "effective_config": {"checked_fields": eff["checked_fields"], "live_fields": eff["live_fields"],
                             "used_fields_known": cen.get("used_fields") is not None, "fields": eff["fields"]},
        "census": {k: v for k, v in cen.items() if k != "findings"},
        "lr_band": band_rec,
        "findings": findings,
    }
    if not maths:
        record["maths_skipped"] = maths_skipped or "the caller did not ask for the mathematics at initialisation"
    # NT-365: a census the machine failed (twice) says nothing about the config; the record says so
    machine = [f for f in violations if f.get("kind") == INFRA_KIND]
    record["infrastructure_error"] = bool(machine)
    if machine:
        record["infrastructure_reason"] = (
            "the machine, not the config: a preflight subprocess ran out of memory (or could not load its DLLs) on "
            "its attempt and on its retry, so the checks could not run; re-run when the machine has memory free "
            "(docs/RUNBOOK.md 'Traps on this machine')")
    record["seconds"] = round(time.perf_counter() - t0, 3)
    _write_record(run_context, record)
    _WATCHED_CFGS.discard(id(cfg))
    if advisory:
        logger.warning("preflight: %d advisory finding(s), recorded in preflight.json and not blocking (the gradient "
                       "share bounds are advisory until the owner decides their design, NT-326; the LR band check "
                       "only warns, NT-329):\n%s", len(advisory),
                       "\n".join(f"  - [{f['kind']}] {f['message']}" for f in advisory))
    if violations:
        text = "\n".join(f"  - [{f['kind']}] {f['message']}" for f in violations)
        if mode == "block":
            more = (f"\n({len(advisory)} advisory finding(s) more, recorded in preflight.json and not blocking)"
                    if advisory else "")
            if machine and len(machine) == len(violations):
                raise PreflightError(f"preflight could not run before training: this is the MACHINE, not the "
                                     f"config. {record['infrastructure_reason']}:\n{text}{more}", record=record)
            head = (f" ({len(machine)} of them the machine, not the config)" if machine else "")
            raise PreflightError(f"preflight failed before training ({len(violations)} violation(s){head}); "
                                 f"PREFLIGHT: warn would only log them:\n{text}{more}", record=record)
        logger.warning("PREFLIGHT: warn - %d violation(s), training goes on; this run is refused by the "
                       "comparator:\n%s", len(violations), text)
    return record


def _write_record(run_context, record: Mapping[str, Any]) -> None:
    run_dir = getattr(run_context, "run_dir", None)
    if run_dir is not None:
        try:
            (Path(run_dir) / "preflight.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        except OSError:
            logger.warning("could not write preflight.json in %s", run_dir, exc_info=True)
    record_in_status(run_context, record)


def status_fields(record: Mapping[str, Any]) -> Dict[str, Any]:
    """What ``status.json`` carries about the preflight (small; the detail is in preflight.json)."""
    census_status = (record.get("census") or {}).get("status")
    findings = record.get("findings", [])
    return {"preflight": record.get("mode"), "preflight_ran": record.get("ran", True),
            "preflight_passed": record.get("passed"),
            "preflight_census": census_status, "preflight_findings": len(findings),
            "preflight_warnings": sum(1 for f in findings if f.get("level") == "warning")}


def record_in_status(run_context, record: Optional[Mapping[str, Any]]) -> None:
    """Merge :func:`status_fields` into the run's status.json (telemetry: never raises). Called after the gate
    and again after ``fit``, because the per-epoch logger rewrites status.json wholesale."""
    run_dir = getattr(run_context, "run_dir", None)
    if run_dir is None or not record:
        return
    path = Path(run_dir) / "status.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        status.update(status_fields(record))
        path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    except Exception:
        logger.warning("could not record the preflight in %s", path, exc_info=True)


# ------------------------------------------------------------------------------------ command line
def _main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="the knob census of the training preflight (NT-325)")
    ap.add_argument("--census-json", nargs=2, metavar=("CONFIG_JSON", "OUT_JSON"),
                    help="run the census of a Config dict (JSON) and write the result (used by the preflight)")
    ap.add_argument("--census", metavar="CONFIG_YAML", help="run the census of a config YAML and print it")
    ap.add_argument("--maths-json", nargs=2, metavar=("CONFIG_JSON", "OUT_JSON"),
                    help="measure the mathematics at initialisation of a Config dict (JSON) and write it (NT-326)")
    ap.add_argument("--parts", nargs="*", help="with --maths-json: terms units gradient overfit")
    ap.add_argument("--steps", type=int, default=None, help="with --maths-json: overfit steps")
    ap.add_argument("--uncalibrated", action="store_true", help="with --maths-json: the run does not calibrate its "
                    "loss weights (train_and_evaluate(calibrate=False)): measure with the configured weights")
    ap.add_argument("--fields", nargs="*", help="restrict to these knobs")
    ap.add_argument("--shard", nargs=2, type=int, metavar=("I", "K"), help="run the I-th of K parts of the knobs")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(argv)
    import neural_trade  # noqa: F401  (puts the CUDA DLLs on PATH before tensorflow)
    if args.census_json:
        cfg_path, out_path = args.census_json
        cfg = Config.from_dict(json.loads(Path(cfg_path).read_text(encoding="utf-8")))
        Path(out_path).write_text(json.dumps(census(cfg, fields=args.fields, shard=args.shard), default=str), encoding="utf-8")
        return 0
    if args.maths_json:
        from neural_trade.registries import load_all
        from neural_trade.training import preflight_maths as pm
        cfg_path, out_path = args.maths_json
        cfg = Config.from_dict(json.loads(Path(cfg_path).read_text(encoding="utf-8")))
        load_all(cfg, strict=False)
        kw = {"steps": args.steps} if args.steps is not None else {}
        kw["calibrated"] = not args.uncalibrated
        Path(out_path).write_text(json.dumps(pm.measure(cfg, parts=tuple(args.parts or pm.PARTS), **kw), default=str),
                                  encoding="utf-8")
        return 0
    if args.census:
        cfg = Config.from_yaml(args.census) if hasattr(Config, "from_yaml") else Config()
        res = run_census(cfg, use_cache=not args.no_cache)
        sys.stdout.write(json.dumps(res, indent=2, default=str) + "\n")
        return 1 if res.get("findings") else 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(_main())
