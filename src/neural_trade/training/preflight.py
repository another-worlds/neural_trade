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
   next choice, flipped) and three observables are compared with the baseline, cheapest first: (a) the initial
   loss terms and the weight signature; (b) the gradient norms; (c) the parameter updates of a fixed gradient
   sequence through the variant's own optimizers (so a learning rate, a momentum or a decay shows). A knob that
   changes none of them fails unless Config declares it inactive in this configuration with a reason
   (``inactive_when``); a declaration that the census contradicts also fails. The census runs in a subprocess so
   that nothing is built in the training process: the real model's initial weights, the Keras name counters and
   the TF op-seed stream are untouched (the golden run is unchanged). Its result is cached by a hash of the
   census-relevant Config values, the code of the packages it exercises and the TF version. The census also runs
   one ``train_step`` and one ``test_step`` of its base model (weights restored afterwards) under a recording
   Config, so the fields it reports as used (the rows of check 1) include those only the training step reads.
3. **The mathematics at initialisation** (NT-326, ``training/preflight_maths.py``): two more CPU subprocesses next to
   the knob shards measure, with the loss weights the first training step uses (after the calibration pass and
   ``ABLATE_LAMBDAS``), the loss terms against their expectations, their units, a gradient census and a one-batch
   overfit, judged against ``configs/preflight_thresholds_v4.yaml``; their findings join the census's. The gradient
   share bounds are advisory (NT-326's fallback until the owner decides their design): a share outside its bounds is
   a ``warning`` finding, recorded and logged, never a block.
4. **The learning rates against their band** (NT-329, :func:`check_lr_band`, in this process, milliseconds): the
   configured main LR and indicator LR against the band that the frozen file ``configs/lr_bands_v1.yaml`` holds for
   this configuration (``runs/experiments/lr_range_v2/SPEC.md``). Outside the band is a ``warning``; no band
   measured is a ``note``. It never blocks.

``PREFLIGHT: block`` (default) raises :class:`PreflightError` before training on a violation; ``warn`` logs it,
and the run records the mode so that the paired comparator refuses a verdict on it. A finding has a level:
``violation`` (blocks under ``block``), ``warning`` (an advisory check that failed: recorded in ``preflight.json``,
counted in ``status.json`` as ``preflight_warnings`` and logged, never blocking) or ``note`` (an observation).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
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
#: packages of neural_trade whose code the census exercises (the cache key hashes their sources)
_CODE_PACKAGES = ("core", "models", "losses", "training", "indicators", "registries", "utils", "metrics", "data")


class PreflightError(RuntimeError):
    """A preflight violation under ``PREFLIGHT: block``. The message lists every finding."""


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


# ------------------------------------------------------------------------------------ effective config
#: the loss weights the calibration pass rescales (training/lambda_calibration.py ``_CALIB_LAMBDA_NAMES``), and the
#: three outer multipliers it rescales when CALIB_OUTER is on
_CALIBRATED = ("LAMBDA_SHORT", "LAMBDA_POINT", "LAMBDA_LONG", "LAMBDA_EXTENDED_TREND", "LAMBDA_DIR", "LAMBDA_VAR",
               "LAMBDA_VOL", "LAMBDA_CRPS", "LAMBDA_SOFT_ECE", "LAMBDA_T_PERP", "LAMBDA_CASIMIR", "LAMBDA_HD",
               "LAMBDA_IFE")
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
            if name in _OPTIMIZER_FIELDS:
                where = _builder_of(requested.get("INDICATOR_OPTIMIZER_NAME" if label == "indicator" else
                                                  "OPTIMIZER_NAME", "adam"))
                where_text = f"; built by {where}; optimizer writes are not traced"
            elif key is not None:
                where = last_writer(model, key, _num_or_none(eff))
                where_text = (f"; the last write of this weight is {where}" if where else
                              "; " + _untraced(_lambda_holder(key)))
            else:
                where = (last_writer(model, "grad_clip_norm", _num_or_none(eff)) if name == "GRAD_CLIP_NORM"
                         else None) or last_cfg_writer(cfg, name)
                holder = _HOLDERS.get(name, "the live object")
                where_text = (f"; the last write is {where}" if where else
                              f"; no traced write (held by {holder}, set from the Config when it was built; "
                              f"something wrote it without the traced setter)")
            msg = (f"{name}: requested {want!r}, effective {eff!r}" + (f" on the {label} optimizer" if label else "")
                   + (f", expected {expected!r} ({rule})" if rule else "") + "; no declared rule explains it" + where_text)
            entry.update(status="violation", expected=expected, changed_by=where)
            findings.append(Finding("effective_config", name, msg, detail=entry.copy()))
        elif by_calibration and effective != effective:
            entry.update(status="explained", rule="a non-finite weight the calibration pass reports; the "
                         "StabilityGuard (NT-038) stops the run on its first step")
        elif by_calibration and not _close(float(effective), float(want), 1e-5):
            # the calibration pass moved it: its change must itself follow the declared rule
            lifted = (want == 0 and name == "LAMBDA_VOL" and vol_floor)
            if want == 0 and not lifted:
                entry.update(status="violation", expected=want, changed_by=last_writer(model, key, effective))
                findings.append(Finding(
                    "effective_config", name, f"{name}: configured 0 came out {effective:.6g}, and no declared "
                    f"rule lifts it (CALIB_VOL_ZERO_TO_FLOOR covers LAMBDA_VOL only; D-058); "
                    f"last write {_writer_text(model, key, effective)}", detail=entry.copy()))
            elif want != 0 and not (lam_min * (1 - 1e-5) <= effective <= lam_max * (1 + 1e-5)):
                entry.update(status="violation", expected=want, changed_by=last_writer(model, key, effective))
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
                findings.append(Finding(
                    "effective_config", name, f"{name}: requested {was!r}, {source} now holds {values.get(name)!r}; "
                    f"no declared rule explains it (written after train_and_evaluate took its snapshot"
                    + (f"; the last write is {where})" if where else "; no traced write)"),
                    detail={"requested": was, "effective": values.get(name), "status": "violation",
                            "changed_by": where}))
                fields_out[name] = {"requested": was, "effective": values.get(name), "source": "config",
                                    "status": "violation", "changed_by": where}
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
    if a != a and b != b:  # both NaN
        return False
    return abs(a - b) > REL_TOL * max(abs(a), abs(b)) + ABS_TOL


def _first_difference(base: Mapping[str, float], var: Mapping[str, float]) -> Optional[Dict[str, Any]]:
    """The observable that changed most (relative), or None when every shared observable is equal."""
    best, best_rel = None, 0.0
    for k in sorted(set(base) | set(var)):
        a, b = base.get(k), var.get(k)
        if a is None or b is None:
            return {"observable": k, "base": a, "variant": b}
        if _differs(a, b):
            rel = abs(a - b) / (max(abs(a), abs(b)) + ABS_TOL)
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
        self._base_delta: Optional[Dict[str, float]] = None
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
        pred = self._forward(base, data)
        if record:
            probe.__class__ = type(cfg)  # stop recording
        return {"model": base, "data": data, "pred": pred}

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
        return {
            "windows": x, "y_raw": y * self.pred_scale + self.pred_mean, "last_close_all": last_close,
            "x": tf.constant(x[:b]), "y": tf.constant(y[:b]), "last_close": tf.constant(last_close[:b].reshape(-1, 1)),
            "ext": tf.constant(ext[:b]),
        }

    def _forward(self, base, data):
        from neural_trade.training.reset import reset_stateful_rngs
        reset_stateful_rngs(base, self.seed)
        return base(data["x"], training=True)

    def _custom(self, cfg: Config, base, *, record: bool = False, reads: Optional[set] = None):
        """The CustomTrainModel of ``cfg`` over ``base``, built as train_and_evaluate builds it. With ``record``
        the model holds a Config that records every field read by its constructor and its loss (the optimizers
        are built from the plain Config). With ``reads`` the model's Config records into that set instead."""
        from neural_trade.training.custom_model import CustomTrainModel
        from neural_trade.training.optim import build_optimizers
        pair = build_optimizers(_recording(cfg, self.opt_reads) if record else cfg)
        model_cfg = (_recording(cfg, self.loss_reads) if record else
                     _recording(cfg, reads) if reads is not None else cfg)
        model = CustomTrainModel(
            base_model=base, pred_scale=self.pred_scale, pred_mean=self.pred_mean, lambda_point=cfg.LAMBDA_POINT,
            lambda_local_trend=cfg.LAMBDA_LOCAL_TREND, lambda_global_trend=cfg.LAMBDA_GLOBAL_TREND,
            lambda_extended_trend=cfg.LAMBDA_EXTENDED_TREND, lambda_dir=cfg.LAMBDA_DIR, config=model_cfg,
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
            batch = (d["x"], d["y"], d["last_close"], d["ext"])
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
        d, pred = built["data"], built["pred"]
        heads = predictive_outputs_type(model.n_horizons)(*pred)
        comps = model.custom_loss(d["x"], d["y"], pred[:3 * model.n_horizons], d["last_close"], d["ext"],
                                  vacuum_overflow=heads.vacuum_overflow)
        out = _flat_floats("loss.", comps)
        out.update(self._signature(built["model"]))
        return out

    def _grad_obs(self, cfg: Config, built, *, keep: bool = False) -> Dict[str, float]:
        """Stage (b): the gradient norms of the variant, per variable group and in all."""
        tf = self.tf
        from neural_trade.core.horizons import predictive_outputs_type
        from neural_trade.training.reset import reset_stateful_rngs
        model, _pair = self._custom(cfg, built["model"])
        d = built["data"]
        reset_stateful_rngs(built["model"], self.seed)
        with tf.GradientTape() as tape:
            pred = model(d["x"], training=True)
            heads = predictive_outputs_type(model.n_horizons)(*pred)
            comps = model.custom_loss(d["x"], d["y"], pred[:3 * model.n_horizons], d["last_close"], d["ext"],
                                      vacuum_overflow=heads.vacuum_overflow)
        variables = model.trainable_variables
        grads = tape.gradient(comps.total, variables)
        out: Dict[str, float] = {}
        main = [g for g, v in zip(grads, variables) if g is not None and id(v) not in model._indicator_var_ids]
        ind = [g for g, v in zip(grads, variables) if g is not None and id(v) in model._indicator_var_ids]
        out["grad.norm_main"] = float(tf.linalg.global_norm(main)) if main else 0.0
        out["grad.norm_indicator"] = float(tf.linalg.global_norm(ind)) if ind else 0.0
        for i, (g, _v) in enumerate(zip(grads, variables)):
            out[f"grad.var{i}"] = 0.0 if g is None else float(tf.norm(tf.convert_to_tensor(g)))
        if keep:
            self._grads = (variables, grads, set(model._indicator_var_ids))
        return out

    def _opt_obs(self, cfg: Config, built) -> Dict[str, float]:
        """Stage (c): the parameter change after a fixed gradient sequence through the variant's optimizers."""
        tf, np = self.tf, self.np
        from neural_trade.training.optim import build_optimizers
        if getattr(self, "_grads", None) is None:
            self._grad_obs(self.cfg, self.base, keep=True)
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
        built = self._build(var_cfg) if rebuilt else self.base
        row["rebuilt_model"] = rebuilt
        effect = _first_difference(self.base_obs, self._loss_obs(var_cfg, built))
        stage = "loss"
        # a declared-inactive knob is checked at the cheapest stage only (a contradiction there is a stale
        # declaration); an undeclared knob goes on through the gradient and the optimizer update
        if effect is None and not inactive:
            if spec.name in self.reads or spec.name in self.loss_reads:  # else no gradient can change
                if self._base_grad is None:
                    self._base_grad = self._grad_obs(self.cfg, self.base, keep=True)
                effect = _first_difference(self._base_grad, self._grad_obs(var_cfg, built))
                stage = "gradient"
            if effect is None:
                if self._base_delta is None:
                    self._base_delta = self._opt_obs(self.cfg, self.base)
                effect = _first_difference(self._base_delta, self._opt_obs(var_cfg, built))
                stage = "optimizer_update"
        row["seconds"] = round(time.perf_counter() - t0, 3)
        if effect is not None:
            row.update(effect=effect, stage=stage)
            row["status"] = "effect"
            if inactive:
                row["declared_inactive"] = inactive
                if strict:
                    row["status"] = "stale_declaration"
                    row["reason"] = inactive
        else:
            row["status"] = "declared_inactive" if inactive else "no_effect"
            if inactive:
                row["reason"] = inactive
        return row


def census(cfg: Config, *, fields: Optional[Sequence[str]] = None, batch: int = 12,
           shard: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """Run the knob census in this process (the training preflight runs it in subprocesses: :func:`run_census`).

    ``fields`` restricts it to named knobs (tests). ``shard=(i, k)`` runs only the i-th of k balanced parts of the
    knobs (the knobs that rebuild the model, which cost most, are spread first); every shard observes its own
    baseline. Returns ``{"fields": {name: row}, "findings": [...], ...}``.
    """
    t0 = time.perf_counter()
    from neural_trade.registries import load_all
    load_all(cfg, strict=False)   # the built-in registries and PLUGINS_DIR: a plugin model, loss or optimizer resolves
    specs = Config.field_specs()
    names = [n for n, s in specs.items() if s.is_knob] if fields is None else list(fields)
    c = _Census(cfg, batch=batch, step=shard is None or int(shard[0]) == 0)
    if shard is not None:
        i, k = int(shard[0]), int(shard[1])
        heavy = [n for n in names if n in c.reads]
        light = [n for n in names if n not in c.reads]
        names = [n for j, n in enumerate(heavy) if j % k == i] + \
                [n for j, n in enumerate(light) if (j + len(heavy)) % k == i]
    rows: Dict[str, Any] = {}
    findings: List[Finding] = []
    if c.step_error is not None:  # (shard 0 only runs the step) the rows would miss what only the training step reads: never a silent pass
        findings.append(Finding("census_error", "(train_step)", "the census could not run one training step on its "
                                f"batch, so the fields only the step reads are unknown: {c.step_error}"))
    for name in names:
        spec = specs[name]
        try:
            row = c.knob(spec)
        except Exception as exc:  # a knob the census cannot observe is a finding, never a silent pass
            logger.exception("preflight census failed on %s", name)
            row = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            findings.append(Finding("census_error", name, f"{name}: the census could not observe it: {exc!r}"))
        rows[name] = row
        if row["status"] == "no_effect":
            findings.append(Finding(
                "no_effect", name, f"{name}: moving it from {row['value']!r} to {row['moved_to']!r} changes no "
                f"initial loss term, no gradient norm and no optimizer update on the census batch. Either the "
                f"code never reads it, or it is inactive in this configuration: declare that in Config "
                f"(inactive_when=...) with the reason", detail={"moved_to": row["moved_to"]}))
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
#: data layout and the training budget. They are left out of the cache key so that the folds and seeds of a
#: scenario share one census. Everything else is in the key.
_NO_KEY = {"SEED", "PREFLIGHT", "EPOCHS", "EARLY", "FOLD_INDEX", "N_FOLDS", "FOLD_LAYOUT", "FOLD_STARTS", "TRAIN_MINUTES",
           "VAL_MINUTES", "CAL_MINUTES", "TEST_MINUTES", "MAX_SEQUENCE_COUNT", "SHUFFLE_BUFFER", "CSV_PATH"}


def _code_hash() -> str:
    global _CODE_HASH
    if _CODE_HASH is None:
        root = Path(__file__).resolve().parent.parent
        h = hashlib.sha256()
        for pkg in _CODE_PACKAGES:
            for p in sorted((root / pkg).rglob("*.py")):
                h.update(p.relative_to(root).as_posix().encode())
                h.update(p.read_bytes())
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


def census_key(cfg: Config, fields: Optional[Sequence[str]] = None, *, calibrated: bool = True) -> str:
    """Cache key of the census of ``cfg``: the census-relevant Config values (every field except the paths, the
    seed, the epoch count and PREFLIGHT itself), the sources of the packages it exercises, the TF version, the
    knobs asked for (all by default), and for the maths part the thresholds file and whether the run calibrates its
    loss weights (the maths judge the weights the first training step uses)."""
    import tensorflow as tf
    specs = Config.field_specs()
    values = {k: v for k, v in cfg.to_dict().items()
              if k not in _NO_KEY and (specs[k].group != "paths" or k == "PLUGINS_DIR")}
    from neural_trade.training.preflight_maths import thresholds_hash
    blob = json.dumps({"v": PREFLIGHT_VERSION, "cfg": values, "code": _code_hash(), "tf": tf.__version__,
                       "fields": sorted(fields) if fields else None,
                       "maths": [thresholds_hash(), bool(calibrated)] if fields is None else None,
                       "plugins": _plugins_hash(getattr(cfg, "PLUGINS_DIR", None))},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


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
    """How many census subprocesses run side by side (NT_PREFLIGHT_WORKERS, default a quarter of the logical
    CPUs, at most 5)."""
    try:
        return max(1, int(os.environ["NT_PREFLIGHT_WORKERS"]))
    except (KeyError, ValueError):
        return max(1, min(5, (os.cpu_count() or 4) // 4))


def run_census(cfg: Config, *, fields: Optional[Sequence[str]] = None, use_cache: bool = True,
               timeout: float = 900.0, workers: Optional[int] = None, maths: bool = True,
               calibrated: bool = True) -> Dict[str, Any]:
    """The knob census of ``cfg`` from the cache, or computed in CPU subprocesses (nothing is built in this
    process): the knobs are split over ``workers`` subprocesses that run side by side, and the parts are merged.
    Adds ``cached`` and ``wall_seconds`` (this call's own cost) to the result. Unless ``fields`` restricts the knobs
    or ``maths`` is False, two more subprocesses measure the mathematics at initialisation (NT-326,
    ``training/preflight_maths.py``) and their judgement joins the findings. ``calibrated``: whether the run
    calibrates its loss weights before training (``train_and_evaluate(calibrate=...)``): the maths measure the
    weights the first training step uses, so they apply the calibration pass (and ``ABLATE_LAMBDAS``) first."""
    t0 = time.perf_counter()
    if os.environ.get(CENSUS_ENV, "").lower() == "skip":
        return {"status": "skipped", "reason": f"{CENSUS_ENV}=skip", "findings": [], "fields": {}, "cached": False,
                "wall_seconds": 0.0}
    key = census_key(cfg, fields, calibrated=calibrated)
    path = _cache_dir() / f"{key}.json"
    if use_cache and path.exists():
        try:
            res = json.loads(path.read_text(encoding="utf-8"))
            res.update(status="done", cached=True, wall_seconds=round(time.perf_counter() - t0, 3), key=key)
            return res
        except (OSError, ValueError):
            logger.warning("unreadable preflight cache entry %s: recomputing", path)
    k = workers or _workers()
    with tempfile.TemporaryDirectory(prefix="nt_preflight_") as tmp:
        cfg_path = Path(tmp) / "config.json"
        cfg_path.write_text(json.dumps(cfg.to_dict(), default=str), encoding="utf-8")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="2", PYTHONIOENCODING="utf-8")
        src_root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = src_root + os.pathsep + env.get("PYTHONPATH", "")
        # (label, the field a failure is reported under, out path, process): every subprocess is named, so a failure
        # says which one failed
        procs = []
        for i in range(k):
            out = Path(tmp) / f"census_{i}.json"
            cmd = [sys.executable, "-m", "neural_trade.training.preflight", "--census-json", str(cfg_path),
                   str(out), "--shard", str(i), str(k)] + (["--fields", *fields] if fields else [])
            procs.append((f"knob census shard {i + 1} of {k}", "(census)", out,
                          subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
        # NT-326: the mathematics at initialisation, in two more CPU subprocesses side by side with the knob shards
        maths_procs = []
        thr = None
        maths_mismatch = None
        if fields is None and maths:
            from neural_trade.training import preflight_maths as pm
            thr = pm.load_thresholds()
            if thr is not None and pm.thresholds_spec(thr) != pm.SPEC:     # never a silent pass: it blocks
                maths_mismatch = Finding(
                    "census_error", "(maths)", f"the mathematics checks were not run: the thresholds file "
                    f"{pm.THRESHOLDS_PATH.name} was calibrated on measurement spec {pm.thresholds_spec(thr)} and the "
                    f"measurement is spec {pm.SPEC} (training/preflight_maths.py SPEC), so its numbers do not apply")
            else:
                steps = int((thr or {}).get("overfit", {}).get("steps", pm.DEFAULT_STEPS))
                for name, part, extra in (("a", ["terms", "units", "gradient"], []),
                                          ("b", ["overfit"], ["--steps", str(steps)])):
                    out = Path(tmp) / f"maths_{name}.json"
                    cmd = [sys.executable, "-m", "neural_trade.training.preflight", "--maths-json", str(cfg_path),
                           str(out), "--parts", *part] + extra + ([] if calibrated else ["--uncalibrated"])
                    maths_procs.append((f"maths subprocess ({', '.join(part)})", f"(maths: {' '.join(part)})", out,
                                        subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                                                         stderr=subprocess.PIPE, text=True)))
        maths_parts = []
        parts, failures = [], []
        for label, where, out, proc in maths_procs + procs:
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate()
                failures.append((label, where, f"timed out after {timeout:g} s"))
                continue
            if proc.returncode != 0 or not out.exists():
                failures.append((label, where, f"exited {proc.returncode}: {(stderr or stdout or '')[-600:]}"))
            else:
                (maths_parts if where.startswith("(maths") else parts).append(
                    json.loads(out.read_text(encoding="utf-8")))
        if failures:
            return {"status": "error",
                    "reason": "preflight subprocess failed: " + " | ".join(f"{lb}: {tx}" for lb, _w, tx in failures),
                    "findings": [Finding("census_error", where, f"the preflight's {label} failed: {text[-400:]}")
                                 .to_dict() for label, where, text in failures],
                    "fields": {}, "cached": False, "wall_seconds": round(time.perf_counter() - t0, 3)}
        res = dict(parts[0])
        res["fields"] = {n: row for part in parts for n, row in part["fields"].items()}
        res["findings"] = [f for part in parts for f in part["findings"]]
        res["knobs"] = sum(part["knobs"] for part in parts)
        res["used_fields"] = sorted({n for part in parts for n in part.get("used_fields", [])})
        res["seconds"] = max(part["seconds"] for part in parts)
        res["workers"] = k
        if maths_mismatch is not None:
            res["findings"].append(maths_mismatch.to_dict())
        if maths_parts:
            from neural_trade.training import preflight_maths as pm
            meas = pm.merge(*maths_parts)
            if thr is None:
                res["findings"].append(Finding(
                    "census_error", "(maths)", f"the thresholds file {pm.THRESHOLDS_PATH.name} is missing, so the "
                    f"mathematics checks cannot be judged").to_dict())
            else:
                meas["thresholds_sha256"] = thr["sha256"]
                res["findings"] += [f.to_dict() for f in pm.judge(meas, thr, Config.from_dict(cfg.to_dict()))]
            res["maths"] = meas
    res.update(status="done", cached=False, key=key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f".{os.getpid()}.tmp")
        tmp_path.write_text(json.dumps(res), encoding="utf-8")
        os.replace(tmp_path, path)
        prune_cache(path.parent)
    except OSError:
        logger.warning("could not write the preflight cache entry %s", path, exc_info=True)
    res["wall_seconds"] = round(time.perf_counter() - t0, 3)
    return res


# ------------------------------------------------------------------------------------ the LR band (NT-329)
#: the frozen band file of the LR range test (runs/experiments/lr_range_v2/SPEC.md section 5). Shipped as a
#: placeholder; written once from the measurement by ``python -m neural_trade.experiments.lr_range band``.
LR_BANDS_PATH = Path(__file__).resolve().parents[3] / "configs" / "lr_bands_v1.yaml"
#: set to a band file to read instead (the test suite reads a fixed placeholder, tests/conftest.py)
LR_BANDS_ENV = "NT_LR_BANDS"
#: Config fields left out of a configuration's LR-band identity (the SPEC's list, section 5): they do not change the
#: optimisation problem at the first step (run control, the data layout and source, observers, serving calibration),
#: or they are the two quantities the check compares. The ``paths`` group is left out as well.
LR_BAND_EXCLUDED = frozenset({
    "SEED", "EPOCHS", "EARLY", "PATIENCE", "SHUFFLE_BUFFER", "TRAIN_METRICS_EVERY", "CALLBACKS",
    "LR_SCHEDULE_BOTH_OPTIMIZERS",
    "CSV_PATH", "SYMBOL", "QUOTE_CURRENCY", "FEE_BPS", "HALF_SPREAD_BPS", "SLIPPAGE_BPS", "WINDOW_STEP",
    "MAX_SEQUENCE_COUNT", "VAL_FRACTION", "CAL_FRACTION", "N_FOLDS", "GAP_POLICY", "FOLD_LAYOUT", "TRAIN_MINUTES",
    "VAL_MINUTES", "CAL_MINUTES", "TEST_MINUTES", "FOLD_STARTS", "FOLD_SPACING_DAYS", "FOLD_INDEX", "DATA_END",
    "DATA_END_PROTECTED_DAYS",
    "PROBE_GRADIENTS", "PROBE_EVERY", "PREFLIGHT", "MONITOR_MODE", "MONITOR_THRESHOLDS", "SEEDED_STOCHASTIC_LAYERS",
    "DETERMINISTIC_GRU", "METRICS", "STEP_METRICS", "VISUALIZATION", "DELTA_SHRINKAGE", "CONFORMAL_SCALE",
    "LR", "INDICATOR_LR_MULT",
})


def lr_band_identity(config) -> str:
    """The identity of a configuration for the LR band (SPEC section 5): a hash of every Config field except the
    ``paths`` group and :data:`LR_BAND_EXCLUDED`. A band measured on the screen layout therefore applies to the same
    configuration on any layout; any other difference (the batch size, a loss weight, the architecture, the
    optimizer) is another identity, which has no band until it is measured. ``config``: a Config or its ``to_dict()``."""
    values = config if isinstance(config, Mapping) else config.to_dict()
    specs = Config.field_specs()
    kept = {k: v for k, v in values.items()
            if k in specs and specs[k].group != "paths" and k not in LR_BAND_EXCLUDED}
    return hashlib.sha256(json.dumps(kept, sort_keys=True, default=str).encode()).hexdigest()[:16]


def lr_bands_path() -> Path:
    env = os.environ.get(LR_BANDS_ENV)
    return Path(env) if env else LR_BANDS_PATH


def _fmt_lr(value: float) -> str:
    return f"{value:.3g}"


def check_lr_band(requested: Mapping[str, Any], *, path=None) -> Tuple[Dict[str, Any], List[Finding]]:
    """The LR-band check (NT-329, D-074 point 3; the SPEC's table in section 5): the configured main LR (``LR``) and
    indicator LR (``LR x INDICATOR_LR_MULT``) against the band the frozen band file holds for this configuration's
    identity. Returns ``(record, findings)``. A value outside its band is a ``warning``; no band (a placeholder file,
    or no entry for this identity) is a ``note``; an unreadable file is a ``warning``. Never a violation: the check
    never blocks. No TensorFlow, no subprocess: it reads one small YAML file."""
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


# ------------------------------------------------------------------------------------ the gate
def gate(cfg: Config, requested: Mapping[str, Any], model, optimizers, *, run_context=None, callbacks=None,
         calib_lambdas: Optional[Mapping[str, Any]] = None, calibrated: bool = False,
         trains: bool = True) -> Dict[str, Any]:
    """The preflight hook of ``train_and_evaluate``: both checks, ``preflight.json``, and ``PreflightError`` in
    'block' mode. Returns the record (also what ``status.json`` carries, see :func:`record_in_status`).
    ``trains=False`` (existing weights are loaded and nothing trains): nothing is checked or blocked, and the record
    says the preflight was not run."""
    t0 = time.perf_counter()
    mode = str(getattr(cfg, "PREFLIGHT", "block"))
    if not trains:
        _WATCHED_CFGS.discard(id(cfg))
        record = {"version": PREFLIGHT_VERSION, "mode": mode, "ran": False, "passed": None, "findings": [],
                  "reason": "no training: existing weights were loaded (MODEL_PATH exists and force is false)",
                  "census": {"status": "not run"}, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        _write_record(run_context, record)
        return record
    # the census is of the REQUESTED configuration; its maths judge the weights the first step uses (calibrated?)
    cen = run_census(Config.from_dict(requested), calibrated=bool(calibrated))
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
            raise PreflightError(f"preflight failed before training ({len(violations)} violation(s)); "
                                 f"PREFLIGHT: warn would only log them:\n{text}{more}")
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
