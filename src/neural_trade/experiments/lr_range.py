"""The learning-rate range test (NT-329, D-074 point 3): ``neural-trade lr-range CONFIG``.

Every rule here is pre-registered: by default in ``runs/experiments/lr_range_v2/SPEC.md`` (committed alone before the
code read it; it supersedes ``lr_range_v1`` before any real run, changing only the lower-edge rule), and with any of
the options of NT-407 on (``--other-group frozen``, ``--curve eval``, ``band --rule v3``) in
``runs/experiments/lr_range_v3/SPEC.md`` (NT-404, D-086; committed alone before this code). The constants below are
those SPECs' numbers. The defaults keep v2's behaviour bit for bit.

    neural-trade lr-range configs/default.yaml --set CSV_PATH=Bitcoin_BTCUSDT.csv \\
        --data-end 2021-05-19T23:00:00 --seeds 0 1 2 [--groups main indicator] [--runs-dir runs] \\
        [--other-group configured|frozen] [--curve train|eval] [--pair-seeds]
    python -m neural_trade.experiments.lr_range band <run dirs> --out configs/lr_bands_v1.yaml [--rule v2|v3]

**One test** (one configuration, one ``DATA_END`` slice, one seed) trains on the **screen layout**
(:data:`SCREEN_LAYOUT`: the 6-hour, about 360-window training block of ``FOLD_INDEX -2``; RUNBOOK "Screen mode"),
through the screen's cached data path and its ``DATA_END`` guard (D-020). The model is built as ``train_and_evaluate``
builds it (the fits, both optimizers, the loss-weight calibration pass, ``ABLATE_LAMBDAS``) and goes through the
training preflight (``training.preflight.gate``, ``preflight.json``; ``PREFLIGHT: block`` stops it before its first
step). Then **two sweeps** from the same starting state (weights, optimizer state, batch sequence, noise streams):

- ``main``: the main optimizer's LR rises exponentially, ``lr_k = lr_lo * 10^(k / steps_per_decade)``, while the
  indicator optimizer stays at its configured ``LR * INDICATOR_LR_MULT``;
- ``indicator``: the indicator optimizer's LR rises the same way while the main one stays at ``LR``.

Two sweeps rather than one tied by ``INDICATOR_LR_MULT``: in a tied sweep the curve diverges when either group
diverges and nothing says which; it cannot test the multiplier, which D-074 lists as unexplained; and the preflight
compares two configured LRs, each against its own band.

Each step is one ``train_step`` (the configured clip, metrics cadence and finite-gradient guard) on ``BATCH_SIZE``
windows drawn without replacement from a seeded permutation of the training block; its recorded loss is the step's
own training loss (the ``total``), computed before its update. **The curve rules** (:class:`CurveTracker`,
:func:`analyse_curve`): a bias-corrected exponential moving average (beta 0.9) smooths the loss; the sweep diverges
at the first step ``k >= 1`` whose loss is not finite or whose smoothed loss exceeds ``m + 3|m|`` (``m`` the lowest
smoothed loss before it: fastai's ``4 m`` for a positive loss), and stops there; ``lr_at_min`` is the LR of the
lowest smoothed loss before the divergence. **The band of one sweep** is ``[lr_at_min / 10, lr_diverge / 3]``: the
lower edge only when that minimum is interior (v2: a sweep whose minimum is at its end gives none), the upper
``lr_hi / 3``, censored, without a divergence; :func:`derive_band` takes the median of each edge over the tests of
one configuration (an edge given by fewer than half of them is null, a lower one flagged ``lower_censored``), and
``band`` writes the frozen file ``configs/lr_bands_v1.yaml`` (D-086 withheld the measured one). The preflight's
LR-band check (``training.preflight.check_lr_band``) reads ``configs/lr_bands_v2.yaml``, which ``band --rule v3``
writes, and applies the v3 rule to it (NT-404 point 3); it still reads a version-1 file by v2's rule.

**The v3 options (NT-407; lr_range_v3 SPEC sections 2-6), each off by default:**

- ``other_group="frozen"`` (section 2): the group a sweep does not move keeps its learning rate at exactly 0.0
  (:attr:`_ModelSweep.frozen_lr`) through the same traced ``train_step`` (its slots and step counter advance, its
  weights cannot: an update is the LR times a finite quantity). After each sweep every variable of the frozen group,
  and every non-trainable weight of the model that is not a metric's variable (the fitted statistics, such as the
  ``TRUNK_INPUT_NORM`` and direction-skip standardisations), is compared with its value at the sweep's start, bit for
  bit (``frozen_group_unchanged``, ``frozen_check``); a breach gives the status ``frozen_moved`` and no edge. The
  variables of the ``tf.keras.metrics.Metric`` objects the model tracks, found by ownership (:func:`metric_variables`),
  are left out of the comparison and listed apart for reading only (NT-414): the finite-gradient guard's counter
  ``nonfinite_grad_steps`` is one, and it moves on every step the guard zeroes, while no update writes a weight.
- ``curve="eval"`` (sections 2-4): after each step a second traced function computes the objective's ``total`` on
  the whole training block in inference mode (``training=False``: no dropout, no noise draw), with the weights after
  that step's update, and the number of loss terms whose non-finite mask fired. It changes no state the training
  reads: it reads the weights, and it puts the per-term mask counters back (:meth:`_ModelSweep._eval_graph`). The
  objective is called as ``test_step`` calls it (``vacuum_overflow=None``): at the default ``VAC_OVERFLOW_FORM`` the
  vacuum-overflow head is exactly 0 in inference mode (``tanh^2 <= 1 = VACUUM_E_MAX``), so passing it would only add a
  constant ``LAMBDA_VAC_OVERFLOW x mean_res^2 / (mean_res^2 + 1e-8)``; under ``signal_energy`` (NT-126) the head is
  live there, and the evaluation leaves the term out as ``val_loss`` does. The curve is that evaluation ``E_k``
  (:class:`EvalCurveTracker`, :func:`analyse_curve_v3`): divergence also on a non-finite training loss and on a
  masked term, the minimum's ``rebound``, the statuses ``masked_at_start`` and ``plateau``, and the status order of
  section 3.
- ``band --rule v3`` (sections 5-6, :func:`derive_band_v3`): per group, ``L*`` the j-th smallest lower edge and
  ``U*`` the j-th largest upper edge of n >= 6 tests on distinct slices, ``j = max{j >= 1: P(Bin(n, 1/2) <= j - 1)
  <= 0.025}`` (:func:`order_statistic_j`), at full precision with their step index; the file
  ``configs/lr_bands_v2.yaml`` (``version: 2``, the rule block), whose groups carry no ``lower`` or ``upper`` key.

With any v3 option on, the summary's ``spec`` and ``spec_sha256`` name the v3 SPEC and its ``sweep`` block records
``other_group``, ``curve`` and ``deterministic_gru``, so a band never mixes the two modes.

The run directory follows the engine's conventions (``experiments.run_context.RunContext``): ``config.yaml``,
``meta.json``, ``env.json``, ``status.json`` (with the preflight's fields), ``preflight.json``, and the test's own
light files ``lr_range.json`` (the summary) and ``lr_range_curve.csv`` (one row per step), all tracked in git (NT-010).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import re
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neural_trade.core.config import Config

logger = logging.getLogger(__name__)

#: the pre-registered rules (runs/experiments/lr_range_v2/SPEC.md; v1 is superseded before any real run)
SPEC_PATH = "runs/experiments/lr_range_v2/SPEC.md"
#: the rules of the v3 options (NT-404, D-086): committed alone before the code of NT-407 read it
SPEC_V3_PATH = "runs/experiments/lr_range_v3/SPEC.md"
VERSION = 1
#: the screen layout (RUNBOOK "Screen mode"; docs/research/2026-09-29-screen-plan.md): the FOLD_INDEX -2 training
#: block of a DATA_END slice is about 360 windows (6 hours of 1-minute bars)
SCREEN_LAYOUT: Dict[str, Any] = {"N_FOLDS": 2, "VAL_FRACTION": 0.1, "CAL_FRACTION": 0.1, "MAX_SEQUENCE_COUNT": 4500,
                                 "FOLD_INDEX": -2, "FOLD_LAYOUT": "tscv"}
LR_LO, LR_HI, STEPS_PER_DECADE = 1e-6, 1.0, 20
#: smoothing: a bias-corrected exponential moving average of the step losses
BETA = 0.9
#: divergence: the smoothed loss exceeds m + DIVERGE_RISE * |m| (fastai's 4 m for m > 0)
DIVERGE_RISE = 3.0
#: a sweep whose smoothed loss never fell by this fraction of its first value gives no lower edge
MIN_DESCENT = 0.01
#: a divergence at k <= this many steps means lr_lo is already unstable: no band
START_STEPS = 2
#: the band of one sweep: [lr_at_min / LOWER_DIVISOR, lr_diverge / UPPER_DIVISOR]
LOWER_DIVISOR, UPPER_DIVISOR = 10.0, 3.0
GROUPS = ("main", "indicator")
SUMMARY_FILE = "lr_range.json"
CURVE_FILE = "lr_range_curve.csv"
CURVE_COLUMNS = ("group", "step", "lr", "lr_main", "lr_indicator", "loss", "smoothed", "grad_norm_main",
                 "grad_norm_indicator", "seconds")
_REPO = Path(__file__).resolve().parents[3]

# ------------------------------------------------------------------------------------ the v3 options (NT-407)
#: ``--other-group``: the group a sweep does not move trains at its configured LR (v2) or is frozen at LR 0.0 (v3)
OTHER_GROUP_MODES = ("configured", "frozen")
#: ``--curve``: the step's own training loss (v2) or the block's inference-mode objective after the step (v3)
CURVE_MODES = ("train", "eval")
#: v3 section 3: a minimum the smoothed curve never rises from by this fraction of s_0 is a plateau
MIN_REBOUND = 0.01
#: the curve's columns under ``--curve eval`` (v3 section 2); ``smoothed`` is then of ``eval_loss``
CURVE_COLUMNS_EVAL = CURVE_COLUMNS + ("eval_loss", "masked_train", "masked_eval", "ind_logit_move", "eval_seconds")
#: v3 section 3: the statuses in the order they are decided (the first that applies)
STATUSES_V3 = ("frozen_moved", "masked_at_start", "diverged_at_start", "no_descent", "min_at_end", "plateau", "ok")
#: ``band --rule``: v2's medians (configs/lr_bands_v1.yaml) or v3's order statistics (configs/lr_bands_v2.yaml)
BAND_RULES = ("v2", "v3")
#: v3 section 5: one-sided error per edge, the warning margin in grid steps, the fewest tests with a bound
RULE_V3_ALPHA = 0.025
RULE_V3_MARGIN_STEPS = 1.5
RULE_V3_MIN_TESTS = 6
#: v3 section 6: the band file's format version
BAND_FILE_VERSION_V3 = 2


def _is_v3(other_group: str, curve: str) -> bool:
    return other_group != "configured" or curve != "train"


# ------------------------------------------------------------------------------------ the schedule and the curve
def lr_schedule(lr_lo: float = LR_LO, lr_hi: float = LR_HI, steps_per_decade: int = STEPS_PER_DECADE) -> np.ndarray:
    """``lr_k = lr_lo * 10^(k / steps_per_decade)`` for ``k = 0 .. K``, ``K = steps_per_decade * log10(lr_hi /
    lr_lo)`` rounded to an integer (121 values at the defaults, 1e-6 to 1.0)."""
    lr_lo, lr_hi, spd = float(lr_lo), float(lr_hi), int(steps_per_decade)
    if not (0.0 < lr_lo < lr_hi) or spd < 1:
        raise ValueError(f"the sweep needs 0 < lr_lo < lr_hi and steps_per_decade >= 1 (got {lr_lo}, {lr_hi}, {spd})")
    k_max = int(round(spd * math.log10(lr_hi / lr_lo)))
    if k_max < START_STEPS + 1:
        raise ValueError(f"the sweep needs more than {START_STEPS + 1} steps (got {k_max + 1})")
    return lr_lo * 10.0 ** (np.arange(k_max + 1, dtype="float64") / spd)


class CurveTracker:
    """SPEC section 3, online: feed the step losses ``L_0, L_1, ...`` with :meth:`add`; it keeps the smoothed loss
    ``s_k = A_k / (1 - beta^(k+1))``, ``A_k = beta A_{k-1} + (1 - beta) L_k`` (so ``s_0 = L_0``), and says when the
    sweep diverges: at the first ``k >= 1`` whose loss is not finite or whose ``s_k > m + rise |m|``, ``m`` the
    lowest ``s_j`` for ``j < k``. A non-finite ``L_0`` cannot start a curve: it counts as a divergence at step 0."""

    def __init__(self, beta: float = BETA, rise: float = DIVERGE_RISE):
        if not 0.0 <= float(beta) < 1.0:
            raise ValueError(f"beta must be in [0, 1), got {beta}")
        self.beta, self.rise = float(beta), float(rise)
        self._avg = 0.0
        self._best: Optional[float] = None
        self.raw: List[float] = []
        self.smoothed: List[Optional[float]] = []
        self.diverged_at: Optional[int] = None
        self.diverged_on: Optional[str] = None

    def add(self, loss: float) -> bool:
        """Record the next step's loss; True when the sweep diverges at this step (then stop feeding it)."""
        if self.diverged_at is not None:
            raise RuntimeError("the sweep already diverged; a curve takes no step after its divergence")
        k = len(self.raw)
        loss = float(loss)
        self.raw.append(loss)
        if not math.isfinite(loss):
            self.smoothed.append(None)
            self.diverged_at, self.diverged_on = k, "non_finite"
            return True
        self._avg = self.beta * self._avg + (1.0 - self.beta) * loss
        s = self._avg / (1.0 - self.beta ** (k + 1))
        self.smoothed.append(s)
        if k >= 1 and self._best is not None and s > self._best + self.rise * abs(self._best):
            self.diverged_at, self.diverged_on = k, "rise"
            return True
        self._best = s if self._best is None else min(self._best, s)
        return False


class EvalCurveTracker:
    """v3 SPEC section 3, online: feed each step's training loss ``L_k``, its evaluation ``E_k`` (the block's
    inference-mode objective after the step's update) and the number of loss terms masked in that evaluation with
    :meth:`add`. The curve is ``E``: ``s_k = A_k / (1 - beta^(k+1))``, ``A_k = beta A_{k-1} + (1 - beta) E_k``. The
    sweep diverges at the first step at which ``L_k`` is not finite (``non_finite_train``; step 0 included), ``E_k``
    is not finite (``non_finite``; step 0 included), ``k >= 1`` and a term was masked (``masked``), or ``k >= 1`` and
    ``s_k > m + rise |m|`` with ``m`` the lowest ``s_j``, ``j < k`` (``rise``), checked in that order. ``smoothed`` is
    None where ``E_k`` is not finite."""

    def __init__(self, beta: float = BETA, rise: float = DIVERGE_RISE):
        if not 0.0 <= float(beta) < 1.0:
            raise ValueError(f"beta must be in [0, 1), got {beta}")
        self.beta, self.rise = float(beta), float(rise)
        self._avg = 0.0
        self._best: Optional[float] = None
        self.train: List[float] = []
        self.raw: List[float] = []
        self.masked: List[int] = []
        self.smoothed: List[Optional[float]] = []
        self.diverged_at: Optional[int] = None
        self.diverged_on: Optional[str] = None

    def add(self, train_loss: float, eval_loss: float, masked_eval: int) -> bool:
        """Record the next step; True when the sweep diverges at this step (then stop feeding it)."""
        if self.diverged_at is not None:
            raise RuntimeError("the sweep already diverged; a curve takes no step after its divergence")
        k = len(self.raw)
        train_loss, eval_loss, masked_eval = float(train_loss), float(eval_loss), int(masked_eval)
        self.train.append(train_loss)
        self.raw.append(eval_loss)
        self.masked.append(masked_eval)
        s: Optional[float] = None
        if math.isfinite(eval_loss):
            self._avg = self.beta * self._avg + (1.0 - self.beta) * eval_loss
            s = self._avg / (1.0 - self.beta ** (k + 1))
        self.smoothed.append(s)
        if not math.isfinite(train_loss):
            reason = "non_finite_train"
        elif s is None:
            reason = "non_finite"
        elif k >= 1 and masked_eval > 0:
            reason = "masked"
        elif k >= 1 and self._best is not None and s > self._best + self.rise * abs(self._best):
            reason = "rise"
        else:
            self._best = s if self._best is None else min(self._best, s)
            return False
        self.diverged_at, self.diverged_on = k, reason
        return True


def _band_of(status: str, lr_at_min: Optional[float], lr_diverge: Optional[float], lr_top: float) -> Dict[str, Any]:
    """SPEC section 4 (v2), one sweep: ``[lr_at_min / 10, lr_diverge / 3]``. The lower edge only when the minimum is
    interior (``ok``): none for ``no_descent`` or ``min_at_end``, the latter flagged ``lower_censored`` (its minimum
    lies beyond the sweep). The upper edge ``lr_top / 3``, censored, without a divergence. Nothing for
    ``diverged_at_start``."""
    if status == "diverged_at_start":
        return {"lower": None, "lower_censored": False, "upper": None, "upper_censored": False}
    interior = status == "ok" and lr_at_min is not None
    lower = lr_at_min / LOWER_DIVISOR if interior else None
    band = {"lower": lower, "lower_censored": status == "min_at_end"}
    if lr_diverge is None:
        return {**band, "upper": lr_top / UPPER_DIVISOR, "upper_censored": True}
    return {**band, "upper": lr_diverge / UPPER_DIVISOR, "upper_censored": False}


def _no_band_v3() -> Dict[str, Any]:
    return {"lower": None, "lower_k": None, "lower_censored": False, "upper": None, "upper_k": None,
            "upper_censored": False}


def _band_of_v3(status: str, k_min: Optional[int], lr_at_min: Optional[float], k_div: Optional[int],
                lr_diverge: Optional[float], lr_top: float) -> Dict[str, Any]:
    """v3 SPEC section 4, one sweep, with the step index of each edge (edges are never rounded):

    - ``ok``: lower ``lr_at_min / 10`` (step ``k_min``); upper ``lr_diverge / 3`` (step ``k_diverge``), or censored
      at ``lr_top / 3`` without a divergence;
    - ``no_descent``: no lower edge; upper ``lr_diverge / 3`` if it diverged, else censored;
    - ``min_at_end``, ``plateau``: no lower edge (the minimum is not shown to be interior; ``lower_censored``), the
      upper edge censored (no divergence, by definition);
    - ``diverged_at_start``, ``masked_at_start``, ``frozen_moved``: no edge."""
    if status in ("diverged_at_start", "masked_at_start", "frozen_moved"):
        return _no_band_v3()
    ok = status == "ok" and lr_at_min is not None
    band: Dict[str, Any] = {"lower": lr_at_min / LOWER_DIVISOR if ok else None, "lower_k": k_min if ok else None,
                            "lower_censored": status in ("min_at_end", "plateau")}
    if lr_diverge is None:
        return {**band, "upper": lr_top / UPPER_DIVISOR, "upper_k": None, "upper_censored": True}
    return {**band, "upper": lr_diverge / UPPER_DIVISOR, "upper_k": k_div, "upper_censored": False}


def _steepest(lrs: Sequence[float], smoothed: Sequence[Optional[float]], k_min: Optional[int]) -> Optional[float]:
    """Diagnostic only (not used for the band): the LR of the most negative slope of s against log10(lr),
    1 <= k <= k_min."""
    steepest, best = None, 0.0
    for k in range(1, (k_min or 0) + 1):
        a, b = smoothed[k - 1], smoothed[k]
        if a is None or b is None:
            continue
        slope = (b - a) / (math.log10(lrs[k]) - math.log10(lrs[k - 1]))
        if slope < best:
            steepest, best = lrs[k], slope
    return steepest


def analyse_curve(lrs: Sequence[float], losses: Sequence[float], *, beta: float = BETA,
                  rise: float = DIVERGE_RISE) -> Dict[str, Any]:
    """The summary of one sweep (SPEC sections 3 and 4) from its schedule ``lrs`` (every planned step) and the losses
    of the steps that ran (a sweep stops at its divergence, so ``len(losses) <= len(lrs)``): the smoothed curve's
    lowest point, the divergence, the status, the diagnostic ``lr_steepest`` and the sweep's band."""
    lrs = [float(x) for x in lrs]
    if not losses:
        raise ValueError("a sweep needs at least one step")
    if len(losses) > len(lrs):
        raise ValueError(f"{len(losses)} losses for a schedule of {len(lrs)} learning rates")
    tracker = CurveTracker(beta=beta, rise=rise)
    for loss in losses:
        if tracker.add(loss):
            break
    k_div = tracker.diverged_at
    end = k_div if k_div is not None else len(tracker.raw)
    finite = [(s, k) for k, s in enumerate(tracker.smoothed[:end]) if s is not None]
    out: Dict[str, Any] = {"steps": len(tracker.raw), "steps_planned": len(lrs), "lr_first": lrs[0],
                           "lr_last": lrs[len(tracker.raw) - 1], "loss_first": tracker.raw[0],
                           "k_diverge": k_div, "lr_diverge": lrs[k_div] if k_div is not None else None,
                           "diverged_on": tracker.diverged_on}
    if finite:
        s_min, k_min = min(finite, key=lambda t: (t[0], t[1]))    # the first index wins a tie
        s0 = tracker.smoothed[0]
        descent = (s0 - s_min) / max(abs(s0), 1e-12)
        out.update(k_min=k_min, lr_at_min=lrs[k_min], smoothed_min=s_min, descent=descent)
    else:
        k_min = None
        out.update(k_min=None, lr_at_min=None, smoothed_min=None, descent=None)
    if k_div is not None and k_div <= START_STEPS:
        status = "diverged_at_start"
    elif out["descent"] is None or out["descent"] < MIN_DESCENT:
        status = "no_descent"
    elif k_div is None and k_min == len(lrs) - 1:
        status = "min_at_end"
    else:
        status = "ok"
    out["status"] = status
    out["lr_steepest"] = _steepest(lrs, tracker.smoothed, k_min)
    out["band"] = _band_of(status, out["lr_at_min"], out["lr_diverge"], lrs[-1])
    out["smoothed"] = list(tracker.smoothed)
    return out


def analyse_curve_v3(lrs: Sequence[float], train_losses: Sequence[float], eval_losses: Sequence[float],
                     masked_eval: Sequence[int], *, frozen_moved: bool = False, beta: float = BETA,
                     rise: float = DIVERGE_RISE) -> Dict[str, Any]:
    """The summary of one sweep under ``--curve eval`` (v3 SPEC sections 3 and 4) from its schedule ``lrs`` (every
    planned step, ``K = len(lrs) - 1``) and, per step that ran, the training loss ``L_k``, the evaluation ``E_k`` and
    the number of terms masked in the evaluation. The curve is ``E`` (:class:`EvalCurveTracker`):

    - ``k_min``: the lowest smoothed value before the divergence step (all steps if none), the first index on a tie;
    - ``descent = (s_0 - s_kmin) / max(|s_0|, 1e-12)``;
    - ``rebound = (max_{k_min < k < end} s_k - s_kmin) / max(|s_0|, 1e-12)``, ``end`` the divergence step or ``K + 1``;
      0 when no step follows ``k_min``;
    - the status, the first that applies: ``frozen_moved`` (the frozen group's weights changed), ``masked_at_start``
      (a term masked in ``E_0``), ``diverged_at_start`` (divergence at ``k <= 2``), ``no_descent`` (``descent <
      0.01``; before ``min_at_end``, since on a curve that never fell by 1% the minimum's place means nothing),
      ``min_at_end`` (no divergence, ``k_min = K``), ``plateau`` (no divergence, ``k_min < K``, ``rebound < 0.01``),
      ``ok``;
    - the band of section 4 with each edge's step index (:func:`_band_of_v3`), and the diagnostic ``lr_steepest``."""
    lrs = [float(x) for x in lrs]
    n = len(eval_losses)
    if not n:
        raise ValueError("a sweep needs at least one step")
    if len(train_losses) != n or len(masked_eval) != n:
        raise ValueError(f"{len(train_losses)} training losses, {n} evaluations and {len(masked_eval)} masked counts: "
                         f"one of each per step")
    if n > len(lrs):
        raise ValueError(f"{n} steps for a schedule of {len(lrs)} learning rates")
    tracker = EvalCurveTracker(beta=beta, rise=rise)
    for train_loss, eval_loss, masked in zip(train_losses, eval_losses, masked_eval):
        if tracker.add(train_loss, eval_loss, masked):
            break
    k_div = tracker.diverged_at
    end = k_div if k_div is not None else len(tracker.raw)
    finite = [(s, k) for k, s in enumerate(tracker.smoothed[:end]) if s is not None]
    k_top = len(lrs) - 1
    out: Dict[str, Any] = {"steps": len(tracker.raw), "steps_planned": len(lrs), "lr_first": lrs[0],
                           "lr_last": lrs[len(tracker.raw) - 1], "loss_first": tracker.train[0],
                           "eval_loss_first": tracker.raw[0], "masked_eval_first": tracker.masked[0],
                           "k_diverge": k_div, "lr_diverge": lrs[k_div] if k_div is not None else None,
                           "diverged_on": tracker.diverged_on}
    if finite:
        s_min, k_min = min(finite, key=lambda t: (t[0], t[1]))    # the first index wins a tie
        s0 = tracker.smoothed[0]
        scale = max(abs(s0), 1e-12)
        later = [s for s in tracker.smoothed[k_min + 1:end] if s is not None]
        out.update(k_min=k_min, lr_at_min=lrs[k_min], smoothed_min=s_min, descent=(s0 - s_min) / scale,
                   rebound=(max(later) - s_min) / scale if later else 0.0)
    else:
        k_min = None
        out.update(k_min=None, lr_at_min=None, smoothed_min=None, descent=None, rebound=None)
    if frozen_moved:
        status = "frozen_moved"
    elif tracker.masked[0] > 0:
        status = "masked_at_start"
    elif k_div is not None and k_div <= START_STEPS:
        status = "diverged_at_start"
    elif out["descent"] is None or out["descent"] < MIN_DESCENT:
        status = "no_descent"
    elif k_div is None and k_min == k_top:
        status = "min_at_end"
    elif k_div is None and out["rebound"] < MIN_REBOUND:
        status = "plateau"
    else:
        status = "ok"
    out["status"] = status
    out["lr_steepest"] = _steepest(lrs, tracker.smoothed, k_min)
    out["band"] = _band_of_v3(status, k_min, out["lr_at_min"], k_div, out["lr_diverge"], lrs[-1])
    out["smoothed"] = list(tracker.smoothed)
    return out


def _mark_frozen_moved(summary: Dict[str, Any]) -> None:
    """v3 SPEC section 3, status 1: the frozen group's weights changed, so the sweep is not the one specified: the
    status ``frozen_moved`` (first in the order, whatever the curve did) and no edge."""
    summary["status"] = "frozen_moved"
    summary["band"] = _no_band_v3()


def run_sweep(step: Callable[[int, float], Mapping[str, Any]], lrs: Sequence[float], *, beta: float = BETA,
              rise: float = DIVERGE_RISE, on_step: Optional[Callable[[int, Mapping[str, Any]], None]] = None,
              curve: str = "train") -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run ``step(k, lr)`` for ``k = 0, 1, ...`` until the curve diverges or the schedule ends. ``step`` returns
    ``{"loss": the step's loss, ...}``; its other keys become columns of the row. Returns ``(rows, summary)``: one
    row per step that ran (``step``, ``lr``, ``loss``, ``smoothed``, ``seconds`` and the step's own keys) and
    :func:`analyse_curve` of the losses.

    ``curve="eval"`` (v3): ``step`` also returns ``eval_loss`` and ``masked_eval`` (and may return its own ``seconds``,
    the train step's alone); the curve is :class:`EvalCurveTracker`'s, ``smoothed`` is of ``eval_loss``, and the
    summary is :func:`analyse_curve_v3`'s."""
    if curve not in CURVE_MODES:
        raise ValueError(f"curve must be one of {CURVE_MODES}, got {curve!r}")
    evaluate = curve == "eval"
    tracker: Any = EvalCurveTracker(beta=beta, rise=rise) if evaluate else CurveTracker(beta=beta, rise=rise)
    rows: List[Dict[str, Any]] = []
    for k, lr in enumerate(lrs):
        t0 = time.perf_counter()
        out = dict(step(k, float(lr)))
        seconds = time.perf_counter() - t0
        loss = float(out.pop("loss"))
        if evaluate:
            diverged = tracker.add(loss, out["eval_loss"], out["masked_eval"])
        else:
            diverged = tracker.add(loss)
        rows.append({"step": k, "lr": float(lr), "loss": loss, "smoothed": tracker.smoothed[-1],
                     "seconds": seconds, **out})
        if on_step is not None:
            on_step(k, rows[-1])
        if diverged:
            break
    if evaluate:
        return rows, analyse_curve_v3(lrs, [r["loss"] for r in rows], [r["eval_loss"] for r in rows],
                                      [r["masked_eval"] for r in rows], beta=beta, rise=rise)
    return rows, analyse_curve(lrs, [r["loss"] for r in rows], beta=beta, rise=rise)


# ------------------------------------------------------------------------------------ the band over tests
def _median(values: Sequence[float]) -> float:
    """The median; for an even count, the geometric mean of the two middle values (the median of the log LRs)."""
    v = sorted(float(x) for x in values)
    n = len(v)
    if n % 2:
        return v[n // 2]
    return math.sqrt(v[n // 2 - 1] * v[n // 2])


def _round_sig(x: Optional[float], *, up: bool, digits: int = 3) -> Optional[float]:
    """``x`` rounded to ``digits`` significant digits, up (the upper edge) or down (the lower edge)."""
    if x is None or not math.isfinite(x) or x <= 0:
        return x
    q = 10.0 ** (math.floor(math.log10(x)) - (digits - 1))
    m = math.ceil(x / q - 1e-9) if up else math.floor(x / q + 1e-9)
    return float(f"{m * q:.{digits}g}")


def aggregate_edges(tests: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """SPEC section 4 (v2), over the tests of one configuration (each a sweep summary with its ``band``): each edge
    is the median of the tests that give it, over at least half of the tests. A lower edge given by fewer than half of
    the tests is null and flagged ``lower_censored: true`` (only an interior minimum gives one, so this is the case
    where most sweeps ended with their minimum at the top). A censored upper edge counts at its censored value; when at
    least half of the tests that give an upper edge did not diverge, the median is censored and the upper edge is null
    with ``upper_censored: true``. Lower edges round down, upper edges up, to 3 significant digits."""
    n = len(tests)
    out: Dict[str, Any] = {"lower": None, "lower_censored": False, "upper": None, "upper_censored": False,
                           "n_tests": n, "n_lower": 0, "n_lower_censored": 0, "n_upper": 0, "n_upper_censored": 0}
    if not n:
        return out
    lowers = [float(t["band"]["lower"]) for t in tests if t["band"].get("lower") is not None]
    uppers = [(float(t["band"]["upper"]), bool(t["band"].get("upper_censored")))
              for t in tests if t["band"].get("upper") is not None]
    n_cens = sum(1 for _, c in uppers if c)
    out.update(n_lower=len(lowers), n_lower_censored=sum(1 for t in tests if t["band"].get("lower_censored")),
               n_upper=len(uppers), n_upper_censored=n_cens)
    if lowers and len(lowers) >= n / 2:
        out["lower"] = _round_sig(_median(lowers), up=False)
    else:
        out["lower_censored"] = True
    if uppers and len(uppers) >= n / 2:
        if n_cens >= len(uppers) / 2:
            out["upper_censored"] = True
        else:
            out["upper"] = _round_sig(_median([u for u, _ in uppers]), up=True)
    return out


def spec_sha256(path: Optional[Path] = None) -> Optional[str]:
    """sha256 of the SPEC with LF line endings (what git stores), or None when it is not here."""
    p = Path(path) if path is not None else _REPO / SPEC_PATH
    try:
        return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    except OSError:
        return None


def spec_v3_sha256() -> Optional[str]:
    """sha256 of the v3 SPEC (``runs/experiments/lr_range_v3/SPEC.md``) with LF line endings."""
    return spec_sha256(_REPO / SPEC_V3_PATH)


def _sweep_mode(summary: Mapping[str, Any], key: str, default: str) -> str:
    return str((summary.get("sweep") or {}).get(key, default))


def _refuse_mixed_modes(summaries: Sequence[Mapping[str, Any]]) -> None:
    """A band is measured one way: the tests may not mix the other group configured and frozen, or the two curves
    (a test recorded before NT-407 has neither key: configured, train)."""
    modes = sorted({_sweep_mode(s, "other_group", "configured") for s in summaries})
    if len(modes) != 1:
        raise ValueError(f"the tests mix the other group {' and '.join(modes)} (--other-group): a band is measured "
                         f"one way")
    curves = sorted({_sweep_mode(s, "curve", "train") for s in summaries})
    if len(curves) != 1:
        raise ValueError(f"the tests mix the curves {' and '.join(curves)} (--curve): a band is measured one way")


def derive_band(summaries: Sequence[Mapping[str, Any]], *, label: Optional[str] = None) -> Dict[str, Any]:
    """One band-file entry from the ``lr_range.json`` summaries of one configuration's range tests (SPEC section 6:
    3 slices x 3 seeds). Refuses summaries of different configurations (identities) or different sweep settings,
    among them a mix of tests run with the other group configured and frozen, or with the two curves."""
    if not summaries:
        raise ValueError("no range test to derive a band from")
    idents = sorted({str(s["identity"]) for s in summaries})
    if len(idents) != 1:
        raise ValueError(f"the tests measure {len(idents)} different configurations ({', '.join(idents)}); a band "
                         f"entry is one configuration's")
    _refuse_mixed_modes(summaries)
    sweeps = sorted({json.dumps(s["sweep"], sort_keys=True) for s in summaries})
    if len(sweeps) != 1:
        raise ValueError(f"the tests used {len(sweeps)} different sweep settings: {sweeps}")
    first = summaries[0]
    entry: Dict[str, Any] = {
        "identity": idents[0],
        "label": label or str(first.get("config_label") or idents[0]),
        "layout": (first.get("layout") or {}).get("name"),
        "calibrated": sorted({bool(s.get("calibrated")) for s in summaries}),
        "sweep": json.loads(sweeps[0]),
        "n_tests": len(summaries),
        "slices": sorted({str((s.get("layout") or {}).get("DATA_END")) for s in summaries}),
        "seeds": sorted({int(s.get("seed", 0)) for s in summaries}),
        "runs": sorted(str(s.get("run_id")) for s in summaries),
    }
    for group in GROUPS:
        tests = [s["groups"][group] for s in summaries
                 if group in (s.get("groups") or {}) and s["groups"][group].get("status") != "not_run"]
        entry[group] = aggregate_edges(tests)
    return entry


def order_statistic_j(n: int, alpha: float = RULE_V3_ALPHA) -> Optional[int]:
    """v3 SPEC section 5: ``j = max {j >= 1 : P(Bin(n, 1/2) <= j - 1) <= alpha}``, in exact arithmetic; None when no
    ``j`` qualifies or ``n`` is below :data:`RULE_V3_MIN_TESTS` (no bound, no warning). At ``alpha = 0.025``: 9 tests
    give 2, 12 give 3, 15 give 4, 17 give 5, 20 give 6; fewer than 6 give none."""
    n = int(n)
    if n < RULE_V3_MIN_TESTS:
        return None
    a, total = Fraction(str(alpha)), 2 ** n
    best, cdf = None, 0
    for j in range(1, n + 1):
        cdf += math.comb(n, j - 1)            # 2^n P(Bin(n, 1/2) <= j - 1)
        if Fraction(cdf, total) > a:
            break                             # the tail only grows with j
        best = j
    return best


def order_statistic_level(n: int, j: int) -> float:
    """``P(Bin(n, 1/2) <= j - 1)``: the one-sided error of a bound at the j-th order statistic of n tests (79/4096 =
    0.0193 at n = 12, j = 3); the bound's confidence is one minus it."""
    return float(Fraction(sum(math.comb(int(n), i) for i in range(int(j))), 2 ** int(n)))


def _test_records(summaries: Sequence[Mapping[str, Any]], group: str) -> List[Dict[str, Any]]:
    """v3 SPEC section 6: one record per test of ``group`` (tests whose group did not run are left out), in slice
    order: the run, slice, seed, status, ``k_min``, the lower edge, ``k_diverge``, the upper edge and whether it is
    censored, the edges at full precision."""
    def num(x, kind):
        return None if x is None else kind(x)

    records = []
    for s in summaries:
        g = (s.get("groups") or {}).get(group)
        if not isinstance(g, Mapping) or g.get("status") == "not_run":
            continue
        band = g.get("band") or {}
        records.append({"run": s.get("run_id"), "slice": str((s.get("layout") or {}).get("DATA_END")),
                        "seed": int(s.get("seed", 0)), "status": g.get("status"), "k_min": num(g.get("k_min"), int),
                        "lower_edge": num(band.get("lower"), float), "k_diverge": num(g.get("k_diverge"), int),
                        "upper_edge": num(band.get("upper"), float),
                        "upper_censored": bool(band.get("upper_censored"))})
    return sorted(records, key=lambda r: (r["slice"], r["seed"]))


def _v2_medians(records: Sequence[Mapping[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    """v2's medians over the records, for reading only (v3 SPEC section 5): the median of the lower edges given, over
    at least half of the tests; the median of the upper edges given (a censored one at its censored value), over at
    least half of the tests, null when at least half of those are censored. At full precision (v2 rounded them)."""
    n = len(records)
    lowers = [float(r["lower_edge"]) for r in records if r["lower_edge"] is not None]
    uppers = [(float(r["upper_edge"]), bool(r["upper_censored"])) for r in records if r["upper_edge"] is not None]
    lower = _median(lowers) if lowers and len(lowers) >= n / 2 else None
    upper = None
    if uppers and len(uppers) >= n / 2 and sum(1 for _, c in uppers if c) < len(uppers) / 2:
        upper = _median([u for u, _ in uppers])
    return lower, upper


def edge_bounds_v3(records: Sequence[Mapping[str, Any]], *, alpha: float = RULE_V3_ALPHA) -> Dict[str, Any]:
    """v3 SPEC section 5, one group: with ``n`` the number of records and ``j = order_statistic_j(n)``,

    - ``lower_edge_bound`` ``L*``: the j-th smallest lower edge, a test without one counting as minus infinity; null
      when at least j tests give none (every non-``ok`` test counts against a "too low" warning);
    - ``upper_edge_bound`` ``U*``: the j-th largest upper edge, a censored test or one without an upper edge counting
      as plus infinity; null when at least j tests are censored or give none;

    each with the step index its test's edge came from (``k_min``, ``k_diverge``), the status counts, ``j``, ``level``
    (``P(Bin(n, 1/2) <= j - 1)``) and v2's medians for reading only. Fewer than 6 records: no bound (j null)."""
    n = len(records)
    j = order_statistic_j(n, alpha)
    counts = {s: 0 for s in STATUSES_V3}
    for r in records:
        counts[str(r["status"])] = counts.get(str(r["status"]), 0) + 1
    lower_median, upper_median = _v2_medians(records)
    out: Dict[str, Any] = {"status_counts": counts, "tests": [dict(r) for r in records], "j": j,
                           "level": order_statistic_level(n, j) if j else None,
                           "lower_edge_bound": None, "lower_edge_bound_k": None,
                           "upper_edge_bound": None, "upper_edge_bound_k": None,
                           "lower_median": lower_median, "upper_median": upper_median}
    if j is None:
        return out

    def lower_key(r):
        return -math.inf if r["lower_edge"] is None else float(r["lower_edge"])

    def upper_key(r):
        return math.inf if r["upper_edge"] is None or r["upper_censored"] else float(r["upper_edge"])

    low = sorted(records, key=lower_key)[j - 1]
    if math.isfinite(lower_key(low)):
        out["lower_edge_bound"], out["lower_edge_bound_k"] = float(low["lower_edge"]), low["k_min"]
    high = sorted(records, key=upper_key, reverse=True)[j - 1]
    if math.isfinite(upper_key(high)):
        out["upper_edge_bound"], out["upper_edge_bound_k"] = float(high["upper_edge"]), high["k_diverge"]
    return out


def _slice_instant(text: str) -> str:
    """A slice's ``DATA_END`` as one spelling of its instant in UTC (``2018-05-01T00:00:00``, ``2018-05-01 00:00:00`` and
    ``2018-05-01T00:00:00+00:00`` are one slice; a naive timestamp is read as UTC, as the data layer reads it); the text
    itself when it is not a timestamp (``None``, the newest data, is one slice too)."""
    import pandas as pd

    try:
        t = pd.Timestamp(text)
    except (TypeError, ValueError):
        return text
    if t is pd.NaT:
        return text
    return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).isoformat()


def derive_band_v3(summaries: Sequence[Mapping[str, Any]], *, label: Optional[str] = None) -> Dict[str, Any]:
    """One band entry under the v3 rule (v3 SPEC sections 5-6) from the ``lr_range.json`` summaries of one
    configuration's range tests, one test per slice. Refuses tests of different identities or different sweep
    settings (the other group, the curve and the deterministic mode included), two tests on one slice, and fewer than
    :data:`RULE_V3_MIN_TESTS` tests (no bound). Each group's block has no ``lower`` or ``upper`` key, so a check that
    reads v2's band finds no edge in it."""
    if not summaries:
        raise ValueError("no range test to derive a band from")
    idents = sorted({str(s["identity"]) for s in summaries})
    if len(idents) != 1:
        raise ValueError(f"the tests measure {len(idents)} different configurations ({', '.join(idents)}); a v3 band "
                         f"is one configuration's")
    _refuse_mixed_modes(summaries)
    sweeps = sorted({json.dumps(s["sweep"], sort_keys=True) for s in summaries})
    if len(sweeps) != 1:
        raise ValueError(f"the tests used {len(sweeps)} different sweep settings: {sweeps}")
    slices = [str((s.get("layout") or {}).get("DATA_END")) for s in summaries]
    instants = [_slice_instant(x) for x in slices]
    repeated = sorted({x for x, t in zip(slices, instants) if instants.count(t) > 1})
    if repeated:
        raise ValueError(f"two or more tests on one slice ({', '.join(repeated)}): the v3 rule's tests are independent "
                         f"draws, one per slice (SPEC section 5)")
    if len(summaries) < RULE_V3_MIN_TESTS:
        raise ValueError(f"{len(summaries)} test(s): the v3 rule needs at least {RULE_V3_MIN_TESTS} (SPEC section 5; "
                         f"fewer give no bound)")
    first = summaries[0]
    entry: Dict[str, Any] = {
        "identity": idents[0],
        "label": label or str(first.get("config_label") or idents[0]),
        "layout": (first.get("layout") or {}).get("name"),
        "calibrated": sorted({bool(s.get("calibrated")) for s in summaries}),
        "sweep": json.loads(sweeps[0]),
        "n_tests": len(summaries),
        "slices": sorted(slices),
        "seeds": sorted({int(s.get("seed", 0)) for s in summaries}),
        "runs": sorted(str(s.get("run_id")) for s in summaries),
    }
    for group in GROUPS:
        entry[group] = edge_bounds_v3(_test_records(summaries, group))
    return entry


def _refuse_overwrite(out: Path, force: bool) -> None:
    """A band file already measured is never overwritten (D-064: a change is a new version) unless ``force``; a
    placeholder is replaced."""
    import yaml

    if out.exists() and not force:
        try:
            current = yaml.safe_load(out.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            current = {}
        if isinstance(current, Mapping) and current.get("status") == "measured":
            raise FileExistsError(f"{out} is a measured band file and is frozen (D-064); write a new version instead")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_band_file(entries: Sequence[Mapping[str, Any]], out: Path, *, force: bool = False) -> Path:
    """Write the frozen band file (status: measured). A file already measured is never overwritten (D-064: a change
    is a new version) unless ``force``; a placeholder is replaced."""
    import yaml

    out = Path(out)
    _refuse_overwrite(out, force)
    doc = {"version": VERSION, "status": "measured", "spec": SPEC_PATH, "spec_sha256": spec_sha256(),
           "created_utc": _utc_stamp(),
           "rule": "band = [median over the range tests of lr_at_min / 10 (interior minima only), median of "
                   "lr_diverge / 3] (lr_range_v2 SPEC section 4)",
           "bands": [dict(e) for e in entries]}
    head = ("# The learning-rate bands of the training preflight (NT-329), measured: written by\n"
            "# `python -m neural_trade.experiments.lr_range band` from the range tests listed per entry. Frozen (D-064):\n"
            "# a change is a new version. Rules: runs/experiments/lr_range_v2/SPEC.md.\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(head + yaml.safe_dump(doc, sort_keys=False, default_flow_style=False))
    return out


def write_band_file_v3(entries: Sequence[Mapping[str, Any]], out: Path, *, force: bool = False) -> Path:
    """Write the v3 band file (v3 SPEC section 6; ``configs/lr_bands_v2.yaml``): ``version: 2``, ``status:
    measured``, the v3 SPEC and its sha256 (LF bytes), and the rule block (``kind: order_statistic``, ``alpha``,
    ``margin_steps``, ``steps_per_decade``: the grid of the entries' sweeps, so a step is the measurement's own
    resolution) the check applies as written. Refused over a measured file (D-064) unless ``force``."""
    import yaml

    out = Path(out)
    entries = [_plain(dict(e)) for e in entries]
    if not entries:
        raise ValueError("no band entry to write")
    grids = sorted({int((e.get("sweep") or {}).get("steps_per_decade", STEPS_PER_DECADE)) for e in entries})
    if len(grids) != 1:
        raise ValueError(f"the entries' sweeps use {len(grids)} grids ({grids}); the rule block holds one")
    _refuse_overwrite(out, force)
    doc = {"version": BAND_FILE_VERSION_V3, "status": "measured", "spec": SPEC_V3_PATH,
           "spec_sha256": spec_v3_sha256(), "created_utc": _utc_stamp(),
           "rule": {"kind": "order_statistic", "alpha": RULE_V3_ALPHA, "margin_steps": RULE_V3_MARGIN_STEPS,
                    "steps_per_decade": grids[0]},
           "bands": entries}
    head = ("# The learning-rate bands of the training preflight under the v3 rule (NT-404, D-086), measured: written by\n"
            "# `python -m neural_trade.experiments.lr_range band --rule v3` from the range tests listed per entry.\n"
            "# Per group: lower_edge_bound (L*) is the j-th smallest lower edge, upper_edge_bound (U*) the j-th largest upper\n"
            "# edge, at full precision with their step index; level = P(Bin(n, 1/2) <= j - 1). Frozen (D-064): a change is\n"
            "# a new version. Rules: runs/experiments/lr_range_v3/SPEC.md.\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(head + yaml.safe_dump(doc, sort_keys=False, default_flow_style=False))
    return out


# ------------------------------------------------------------------------------------ the layout and the slices
def screen_layout_config(cfg: Config, sets: Optional[Mapping[str, Any]] = None) -> Config:
    """``cfg`` on the screen layout (:data:`SCREEN_LAYOUT`), then ``sets`` (so an explicit setting wins)."""
    out = cfg.copy(**SCREEN_LAYOUT)
    return out.copy(**dict(sets)) if sets else out


def _layout_record(cfg: Config) -> Dict[str, Any]:
    values = {k: getattr(cfg, k) for k in SCREEN_LAYOUT}
    return {"name": "screen" if values == SCREEN_LAYOUT else "modified", **values,
            "DATA_END": None if cfg.DATA_END is None else str(cfg.DATA_END), "CSV_PATH": str(cfg.CSV_PATH)}


def check_data_end(cfg: Config) -> None:
    """The screen's DATA_END guard (D-020; ``experiments.screen._preflight_data_end``): a slice inside the file's
    protected span, or no slice on a file longer than it, is refused before anything is built."""
    from neural_trade.experiments.screen import _preflight_data_end

    trial = SimpleNamespace(config=cfg, index=0, data_end=cfg.DATA_END)
    _preflight_data_end([trial], SimpleNamespace(where=lambda: "lr-range"))


def _slug(text: Optional[str]) -> str:
    return re.sub(r"[^0-9A-Za-z]", "", str(text))[:13] if text else "newest"


def _finite_or_none(x: Any) -> Any:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    return f if math.isfinite(f) else None


def _plain(obj: Any) -> Any:
    """``obj`` with every non-finite float replaced by None (strict JSON)."""
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return _finite_or_none(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _write_status(run_dir: Path, **fields: Any) -> None:
    """Merge ``fields`` into the run's status.json (keeps what the preflight wrote; telemetry: never raises)."""
    path = Path(run_dir) / "status.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        status.update(_plain(fields))
        path.write_text(json.dumps(status, indent=2, allow_nan=False), encoding="utf-8")
    except Exception:
        logger.warning("could not write %s", path, exc_info=True)


# ------------------------------------------------------------------------------------ the model sweep
def optimizer_snapshot(opt, var_list) -> List[Tuple[Any, np.ndarray]]:
    """Create every variable of ``opt`` for ``var_list`` without an update, and return ``(variable, value)`` pairs that
    put the state a training step changes back exactly (:func:`restore_optimizer`): the step counter and the slots.
    Keras 2.10's OptimizerV2 (adam, sgd, rmsprop, nadam) creates them in ``_create_all_weights``, and its
    ``variables()`` holds the counter and the slots (its hyperparameters are separate and a step never changes them);
    the experimental optimizers (adamw) create them in ``build``, and their ``variables()`` holds the slots only, so
    the step counter (Adam's bias correction) and the learning-rate variable are added. Both creations are idempotent,
    so the first training step finds the variables made."""
    import tensorflow as tf

    if var_list:
        if hasattr(opt, "_create_all_weights"):
            opt._create_all_weights(list(var_list))
        elif hasattr(opt, "build"):
            opt.build(list(var_list))
    held = list(opt.variables()) + [opt.iterations, getattr(opt, "_learning_rate", None)]
    out, seen = [], set()
    for v in held:
        if isinstance(v, tf.Variable) and id(v) not in seen:
            seen.add(id(v))
            out.append((v, v.numpy()))
    return out


def restore_optimizer(snapshot: Sequence[Tuple[Any, np.ndarray]]) -> None:
    for v, value in snapshot:
        v.assign(value)


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def metric_variables(model) -> Dict[int, str]:
    """The variables of every ``tf.keras.metrics.Metric`` the model tracks, found by ownership (NT-414): ``{id of the
    variable: "<metric name>/<variable name>"}``, the label for reading.

    A metric is any ``Metric`` object reachable from the model the way Keras tracks it: the objects that attribute
    tracking put in ``_self_tracked_trackables`` (layers, nested models, metrics, and the values of tracked lists and
    dicts), each layer's ``_metrics``, and the model's ``metrics`` property (the compiled ones and those the model
    lists, such as its epoch accumulators). A variable counts as a metric's when such an object holds it among its own
    ``variables``, whatever its name: a non-trainable weight named like a metric's (``total``) that no metric owns is
    not one. The walk only reads attributes: it creates nothing and changes no state."""
    import tensorflow as tf

    metric_cls = tf.keras.metrics.Metric
    structure_cls = tf.__internal__.tracking.TrackableDataStructure
    owned: Dict[int, str] = {}
    seen = set()
    queue = [model, *list(getattr(model, "metrics", None) or ())]
    while queue:
        obj = queue.pop(0)
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, metric_cls):
            for v in obj.variables:
                owned.setdefault(id(v), f"{obj.name}/{v.name}")
        queue.extend(getattr(obj, "_self_tracked_trackables", None) or ())
        queue.extend(getattr(obj, "_metrics", None) or ())
        if isinstance(obj, structure_cls):
            queue.extend(obj._values)
    return owned


def _max_abs_change(start: Sequence[np.ndarray], end: Sequence[np.ndarray]) -> float:
    """The largest absolute difference between two lists of arrays (inf when a value became non-finite)."""
    worst = 0.0
    for a, b in zip(start, end):
        if not a.size:
            continue
        with np.errstate(invalid="ignore", over="ignore"):
            d = np.abs(b.astype("float64") - a.astype("float64"))
        m = float(np.max(d)) if np.all(np.isfinite(d)) else math.inf
        worst = max(worst, m)
    return worst


class _ModelSweep:
    """One range test's model, built once: every sweep restarts it from the same state (the weights after the fits
    and the calibration pass, the optimizers' initial variables, the seeded noise streams, the same batches) and runs
    the configured ``train_step`` through one traced function.

    ``other_group="frozen"`` (v3 SPEC section 2): the optimizer of the group a sweep does not move gets
    :attr:`frozen_lr`, exactly 0.0, before every step, through the same traced step (Keras keeps the LR in a variable,
    so the step is not traced again). ``curve="eval"`` (v3 SPEC sections 2-3): after each step a second traced
    function evaluates the whole training block in inference mode (:meth:`_eval_graph`)."""

    #: the learning rate of the frozen group under ``other_group="frozen"`` (v3 SPEC section 2): exactly 0.0. A class
    #: attribute so that a test can plant a moving "frozen" group and see the check catch it.
    frozen_lr = 0.0

    def __init__(self, cfg: Config, model, pair, arrays: Tuple[np.ndarray, ...], seed: int, n_steps: int, *,
                 other_group: str = "configured", curve: str = "train"):
        import tensorflow as tf

        if other_group not in OTHER_GROUP_MODES:
            raise ValueError(f"other_group must be one of {OTHER_GROUP_MODES}, got {other_group!r}")
        if curve not in CURVE_MODES:
            raise ValueError(f"curve must be one of {CURVE_MODES}, got {curve!r}")
        self.tf, self.cfg, self.model, self.pair, self.seed = tf, cfg, model, pair, int(seed)
        self.other_group, self.curve = other_group, curve
        self.x, self.y, self.lc, self.ext = arrays[:4]
        self._arrays = tuple(arrays)   # NT-320: a fifth, the unsigned labels, with the unsigned head
        n = int(self.x.shape[0])
        self.batch = min(int(cfg.BATCH_SIZE), n)
        ind_ids = set(getattr(model, "_indicator_var_ids", set()))
        self.ind_vars = [v for v in model.trainable_variables if id(v) in ind_ids]
        self.main_vars = [v for v in model.trainable_variables if id(v) not in ind_ids]
        self._weights0 = model.get_weights()
        self._opt0 = (optimizer_snapshot(pair.main, self.main_vars)
                      + optimizer_snapshot(pair.indicator, self.ind_vars))
        self.lr_main0 = float(cfg.LR)
        self.lr_ind0 = float(cfg.LR) * float(cfg.INDICATOR_LR_MULT)
        # the batch sequence (SPEC section 2): BATCH_SIZE windows without replacement from a seeded permutation,
        # redrawn when it runs out; the same for every sweep
        rng = np.random.default_rng(self.seed)
        perm, pos, self._batches = rng.permutation(n), 0, []
        for _ in range(int(n_steps)):
            if pos + self.batch > n:
                perm, pos = rng.permutation(n), 0
            self._batches.append(perm[pos:pos + self.batch])
            pos += self.batch
        self._fn = tf.function(self._step_graph)
        if curve == "eval":
            counters = getattr(model, "_mask_counters", None)
            if not isinstance(getattr(counters, "_state", None), tf.Variable):
                raise TypeError("--curve eval needs the model's per-term mask counters as one vector variable "
                                "(CustomTrainModel._mask_counters, NT-355)")
            # every sweep starts from _weights0 (reset), so the indicator logits start at these values in every sweep
            self._ind0 = [tf.constant(v.numpy()) for v in self.ind_vars]
            # the whole training block, for the evaluation after each step (v3 SPEC section 2)
            self._block = tuple(tf.constant(a) for a in arrays)
            self._eval_fn = tf.function(self._eval_graph)

    def _step_graph(self, x, y, lc, ext, *unsigned):
        m = self.model
        # the step's own loss and pre-clip group norms: the accumulators restart before the step
        m._step_means["loss"].reset_state()
        m._grad_health["grad_norm_max_main"].reset_state()
        m._grad_health["grad_norm_max_indicator"].reset_state()
        logs = m.train_step((x, y, lc, ext) + tuple(unsigned))   # NT-320: the unsigned labels, with the head
        return (logs["loss"], m._grad_health["grad_norm_max_main"].result(),
                m._grad_health["grad_norm_max_indicator"].result())

    def _eval_graph(self, x, y, lc, ext, *unsigned):
        """The evaluation after a step (v3 SPEC section 2): the objective's ``total`` on the whole training block in
        inference mode, the number of loss terms whose non-finite mask fired in it, and the largest absolute change of
        any indicator logit since the sweep's start (``ind_logit_move``, logit units).

        It changes no state the training reads. ``training=False``: no dropout mask and no noise draw, so no seeded
        generator advances (Dropout takes its identity branch, ``VacuumSaturationNoise`` returns its input). It never
        touches the optimizers, the clip-norm variable, the loss weights, the step means or the gradient health: it
        calls the model and the objective, not ``test_step`` (whose epoch accumulators the step means are). The
        objective tallies the per-term mask counters (one vector variable, NT-355); they are read before and after
        it, and put back, so the evaluation counts nothing there. The objective is called as ``test_step`` calls it,
        ``vacuum_overflow=None``: at the default ``VAC_OVERFLOW_FORM`` the vacuum-overflow head is exactly 0 in
        inference mode, and its term would only add a constant; under ``signal_energy`` (NT-126) the head is live
        there, and the term stays out as it does from ``val_loss``."""
        tf = self.tf
        m = self.model
        counters = m._mask_counters._state
        before = tf.identity(counters.read_value())
        y_pred, u = m(x, training=False), None
        if m._unsigned is not None:   # NT-320: the unsigned head's logits split off by name, its term included
            y_pred, u = m._unsigned.split(y_pred, unsigned[0] if unsigned else None)
        c = m.custom_loss(x, y, y_pred[:3 * m.n_horizons], lc, ext, vacuum_overflow=None, unsigned=u)
        after = tf.identity(counters.read_value())
        counters.assign(before)
        # a float32 count (exact for these small whole numbers): no integer reduction in the graph, whose GPU kernels
        # this machine has failed to JIT-compile before (NT-354, the int64 FloorMod)
        masked = tf.reduce_sum(tf.cast(after > before, tf.float32))
        if self.ind_vars:
            move = tf.reduce_max(tf.stack([tf.reduce_max(tf.abs(v - v0)) for v, v0 in zip(self.ind_vars, self._ind0)]))
        else:
            move = tf.constant(0.0, dtype=tf.float32)
        return c.total, masked, move

    def reset(self) -> None:
        from neural_trade.training.reset import reset_stateful_rngs

        self.model.set_weights(self._weights0)
        restore_optimizer(self._opt0)
        reset_stateful_rngs(self.model, self.seed)

    def snapshot(self) -> Dict[str, List[np.ndarray]]:
        """Copies of both groups' trainable variables and of all the model's non-trainable weights (the metrics'
        variables among them: :meth:`frozen_check` sets those apart)."""
        return {"main": [np.array(v.numpy(), copy=True) for v in self.main_vars],
                "indicator": [np.array(v.numpy(), copy=True) for v in self.ind_vars],
                "non_trainable": [np.array(w.numpy(), copy=True) for w in self.model.non_trainable_weights]}

    def frozen_check(self, group: str, start: Mapping[str, Sequence[np.ndarray]]) -> Dict[str, Any]:
        """v3 SPEC section 2, after a sweep of ``group`` from the state ``start`` (:meth:`snapshot` at its start):
        every variable of the frozen group (the other one), and every non-trainable weight of the model that is not a
        metric's variable, compared with its start, bit for bit. ``unchanged`` is False on any difference among them;
        ``max_abs_change`` 0 with a difference would be a zero whose sign flipped (``-0.0 - (-0.0) = +0.0``, the only
        change an update of LR 0 can make). ``swept_max_abs_change`` says whether the swept group moved at all.

        The non-trainable weights compared are the fitted statistics (such as ``TRUNK_INPUT_NORM``'s and the direction
        skip's standardisation), which no step writes. The variables of the ``tf.keras.metrics.Metric`` objects the
        model tracks, found by ownership (:func:`metric_variables`), are left out (NT-414): the finite-gradient guard's
        counter ``nonfinite_grad_steps`` is one, and it counts every step whose update the guard zeroes, so it moves
        while no weight does (lr_range_v3 test 9, F1). They are listed for reading only: ``metric_variables`` (each
        labelled ``<metric>/<variable>``), ``n_metric_variables`` and ``metric_variables_changed``.
        ``n_non_trainable`` counts every non-trainable weight, the metric variables included; ``non_trainable_unchanged``
        and ``non_trainable_changed`` are over the others."""
        frozen = "indicator" if group == "main" else "main"
        end = self.snapshot()
        names = {"main": [v.name for v in self.main_vars], "indicator": [v.name for v in self.ind_vars]}
        non_trainable = list(self.model.non_trainable_weights)
        metric = metric_variables(self.model)
        changed = [nm for nm, a, b in zip(names[frozen], start[frozen], end[frozen]) if not _same_bits(a, b)]
        compared, left_out = [], []
        for w, a, b in zip(non_trainable, start["non_trainable"], end["non_trainable"]):
            if id(w) in metric:
                left_out.append((metric[id(w)], _same_bits(a, b)))
            else:
                compared.append((w.name, _same_bits(a, b)))
        changed_nt = [nm for nm, same in compared if not same]
        return {"group": frozen, "unchanged": not changed and not changed_nt,
                "n_variables": len(names[frozen]), "n_changed": len(changed),
                "max_abs_change": _max_abs_change(start[frozen], end[frozen]), "changed": changed[:10],
                "non_trainable_unchanged": not changed_nt, "n_non_trainable": len(non_trainable),
                "non_trainable_changed": changed_nt[:10],
                "swept_max_abs_change": _max_abs_change(start[group], end[group]),
                "n_metric_variables": len(left_out), "metric_variables": [label for label, _ in left_out],
                "metric_variables_changed": [label for label, same in left_out if not same]}

    def _mask_counts(self) -> np.ndarray:
        return np.array(self.model._mask_counters._state.numpy(), copy=True)

    def step_fn(self, group: str) -> Callable[[int, float], Dict[str, Any]]:
        tf = self.tf
        frozen = self.other_group == "frozen"
        evaluate = self.curve == "eval"

        def step(k: int, lr: float) -> Dict[str, Any]:
            lr_main = lr if group == "main" else (self.frozen_lr if frozen else self.lr_main0)
            lr_ind = lr if group == "indicator" else (self.frozen_lr if frozen else self.lr_ind0)
            self.pair.main.learning_rate = lr_main
            self.pair.indicator.learning_rate = lr_ind
            idx = self._batches[k]
            if not evaluate:
                loss, g_main, g_ind = self._fn(*(tf.constant(a[idx]) for a in self._arrays))
                return {"loss": float(loss), "lr_main": lr_main, "lr_indicator": lr_ind,
                        "grad_norm_main": float(g_main), "grad_norm_indicator": float(g_ind)}
            counts0 = self._mask_counts()
            t0 = time.perf_counter()
            loss, g_main, g_ind = self._fn(*(tf.constant(a[idx]) for a in self._arrays))
            row = {"loss": float(loss), "lr_main": lr_main, "lr_indicator": lr_ind,
                   "grad_norm_main": float(g_main), "grad_norm_indicator": float(g_ind)}
            seconds = time.perf_counter() - t0
            masked_train = int(np.count_nonzero(self._mask_counts() > counts0))
            t0 = time.perf_counter()
            e_loss, masked_eval, move = self._eval_fn(*self._block)
            row.update(eval_loss=float(e_loss), masked_eval=int(round(float(masked_eval))), ind_logit_move=float(move))
            row.update(masked_train=masked_train, seconds=seconds, eval_seconds=time.perf_counter() - t0)
            return row
        return step


def _training_arrays(train_ds) -> Tuple[np.ndarray, ...]:
    """The training block's windows, scaled targets, last closes and past deltas, and with the unsigned head (NT-320)
    its labels, read from the screen path's ``train_ds`` (one pass; its order does not matter, the sweep draws its own
    batches)."""
    parts: List[List[np.ndarray]] = [[] for _ in train_ds.element_spec]
    for batch in train_ds:
        for i, t in enumerate(batch):
            parts[i].append(np.asarray(t))
    return tuple(np.concatenate(p).astype("float32") for p in parts)


def _build_model(cfg: Config, seed: int, *, calibrate: bool = True,
                 cache: Optional[Dict[str, Any]] = None) -> SimpleNamespace:
    """The model of one range test, as ``train_and_evaluate`` builds it, in its order: the seeds and the arithmetic
    rewrite, the screen's data path (``cache``), the model under seeded stochastic layers, the trunk-norm and
    direction-skip fits, both optimizers, the training model with its noise streams reset from ``seed``, the
    loss-weight calibration pass (``calibrate``), ``ABLATE_LAMBDAS`` and ``compile``. Returns ``prepared``, ``model``,
    ``pair``, ``calib`` and ``timing`` (``load_s``, ``prep_s``, ``build_s``, ``calib_s``)."""
    from neural_trade.experiments.screen import (_fit_direction_skip, _fit_trunk_norm, _fit_unsigned_head,
                                                 _prepare_trial_data)
    from neural_trade.registries.models import Models
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.training.lambda_calibration import calibrate_loss_weights
    from neural_trade.training.lambdas import ablate
    from neural_trade.training.optim import build_optimizers
    from neural_trade.training.reset import reset_stateful_rngs, seeded_stochastic_layers
    from neural_trade.utils.seeding import seed_everything, set_arithmetic_rewrite

    cache = {} if cache is None else cache
    seed_everything(seed)
    set_arithmetic_rewrite(cfg)
    timing: Dict[str, Any] = {}
    prepared = _prepare_trial_data(cfg, cache)
    timing.update(load_s=prepared.load_s, prep_s=prepared.prep_s)

    t0 = time.perf_counter()
    with seeded_stochastic_layers():
        base_model = Models.build(cfg.MODEL_NAME, cfg)
    _fit_trunk_norm(cfg, base_model, prepared)
    _fit_direction_skip(cfg, base_model, prepared)
    _fit_unsigned_head(cfg, base_model, prepared)   # NT-320; nothing runs without the head
    pair = build_optimizers(cfg)
    pred_scale = float(np.std(prepared.y_train)) if np.std(prepared.y_train) > 0 else 1.0
    model = CustomTrainModel(base_model=base_model, pred_scale=pred_scale, pred_mean=float(np.mean(prepared.y_train)),
                             lambda_point=cfg.LAMBDA_POINT, lambda_local_trend=cfg.LAMBDA_LOCAL_TREND,
                             lambda_global_trend=cfg.LAMBDA_GLOBAL_TREND,
                             lambda_extended_trend=cfg.LAMBDA_EXTENDED_TREND, lambda_dir=cfg.LAMBDA_DIR, config=cfg,
                             indicator_optimizer=pair.indicator, inputs=base_model.inputs, outputs=base_model.outputs)
    reset_stateful_rngs(model, seed)
    timing["build_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    calib = calibrate_loss_weights(model, prepared.train_ds, cfg, prepared.n_train) if calibrate else None
    if cfg.ABLATE_LAMBDAS:
        ablate(model, cfg.ABLATE_LAMBDAS)
    model.compile(optimizer=pair.main)
    timing["calib_s"] = time.perf_counter() - t0
    return SimpleNamespace(prepared=prepared, model=model, pair=pair, calib=calib, timing=timing)


def _nearest_step(lr: float, lr_lo: float, steps_per_decade: int, k_top: int) -> Optional[int]:
    """The schedule's step nearest to ``lr`` (5e-3 lies at k = 73.98 on the default grid: k = 74), or None off it."""
    if not (lr > 0.0):
        return None
    k = int(round(int(steps_per_decade) * math.log10(float(lr) / float(lr_lo))))
    return k if 0 <= k <= k_top else None


def range_test(cfg: Config, *, data_end: Optional[str] = None, seed: Optional[int] = None,
               groups: Sequence[str] = GROUPS, calibrate: bool = True, runs_dir="runs", name: Optional[str] = None,
               tags: Sequence[str] = (), lr_lo: float = LR_LO, lr_hi: float = LR_HI,
               steps_per_decade: int = STEPS_PER_DECADE, config_label: Optional[str] = None,
               cache: Optional[Dict[str, Any]] = None, check_slice: bool = True,
               other_group: str = "configured", curve: str = "train") -> Dict[str, Any]:
    """One range test of ``cfg`` (already on the screen layout: :func:`screen_layout_config`) at the slice
    ``data_end`` (else ``cfg.DATA_END``) and ``seed`` (else ``cfg.SEED``): a run directory with the sweeps of
    ``groups``. Returns the summary written to ``lr_range.json`` (with ``run_dir``). Raises
    ``InvalidConfigurationError`` (``ScreenError``) for a refused slice before anything is written, and
    ``PreflightError`` when the preflight blocks (the run directory then holds ``preflight.json`` and a status that
    says so). ``check_slice=False``: the caller already ran the slice guard (:func:`run_range_tests`).

    ``other_group`` (``configured`` | ``frozen``) and ``curve`` (``train`` | ``eval``) are the v3 options (module
    docstring; ``runs/experiments/lr_range_v3/SPEC.md``); their defaults are v2's test, bit for bit."""
    import tensorflow as tf

    from neural_trade.experiments.run_context import RunContext
    from neural_trade.registries import load_all
    from neural_trade.training import preflight

    t_start = time.perf_counter()
    groups = list(dict.fromkeys(groups))
    unknown = [g for g in groups if g not in GROUPS]
    if unknown or not groups:
        raise ValueError(f"groups must be a non-empty subset of {GROUPS}, got {list(groups)}")
    if other_group not in OTHER_GROUP_MODES:
        raise ValueError(f"other_group must be one of {OTHER_GROUP_MODES}, got {other_group!r}")
    if curve not in CURVE_MODES:
        raise ValueError(f"curve must be one of {CURVE_MODES}, got {curve!r}")
    v3 = _is_v3(other_group, curve)
    frozen, evaluate = other_group == "frozen", curve == "eval"
    lrs = lr_schedule(lr_lo, lr_hi, steps_per_decade)
    seed = int(cfg.SEED if seed is None else seed)
    # the screen layout forces seeded stochastic layers (RUNBOOK "Screen mode"): every sweep restarts its noise
    cfg = cfg.copy(DATA_END=data_end if data_end is not None else cfg.DATA_END, SEEDED_STOCHASTIC_LAYERS=True)
    load_all(cfg, plugins_dir=getattr(cfg, "PLUGINS_DIR", None), strict=False)
    if check_slice:
        check_data_end(cfg)
    cache = {} if cache is None else cache
    meta = {"lr_range": {"spec": SPEC_V3_PATH if v3 else SPEC_PATH, "config": config_label, "groups": groups,
                         "data_end": cfg.DATA_END}}
    if v3:
        meta["lr_range"].update(other_group=other_group, curve=curve)
    ctx = RunContext.create(cfg, root=runs_dir, seed=seed, tags=["lr_range", *tags],
                            name=name or f"lr-range-{_slug(cfg.DATA_END)}-s{seed}", meta=meta)
    cfg = ctx.config
    requested = preflight.requested_of(cfg)     # the configuration as requested, before anything is built (NT-325)
    _write_status(ctx.run_dir, run_id=ctx.run_id, kind="lr_range", done=False, phase="data", error=None)
    built = _build_model(cfg, seed, calibrate=calibrate, cache=cache)
    model, pair, prepared, calib, timing = built.model, built.pair, built.prepared, built.calib, built.timing

    _write_status(ctx.run_dir, phase="preflight")
    t0 = time.perf_counter()
    try:
        pf = preflight.gate(cfg, requested, model, pair, run_context=ctx, callbacks=[], calib_lambdas=calib,
                            calibrated=calibrate, trains=True)
    except preflight.PreflightError as exc:
        _write_status(ctx.run_dir, done=True, phase="preflight", error=f"PreflightError: {str(exc)[:2000]}")
        tf.keras.backend.clear_session()
        raise
    timing["preflight_s"] = time.perf_counter() - t0

    arrays = _training_arrays(prepared.train_ds)
    sweep = _ModelSweep(cfg, model, pair, arrays, seed, len(lrs), other_group=other_group, curve=curve)
    k_configured_ind = _nearest_step(sweep.lr_ind0, lrs[0], steps_per_decade, len(lrs) - 1)
    rows_all: List[Dict[str, Any]] = []
    out_groups: Dict[str, Any] = {}
    step_seconds: List[float] = []
    eval_seconds: List[float] = []
    first_step_s: Optional[float] = None
    first_eval_s: Optional[float] = None
    for group in GROUPS:
        if group not in groups:
            continue
        if group == "indicator" and not sweep.ind_vars:
            out_groups[group] = {"status": "not_run", "reason": "the model has no trainable indicator variable "
                                 "(FREEZE_INDICATOR_PERIODS, or no learnable indicators)"}
            continue
        sweep.reset()
        start = sweep.snapshot() if frozen else None
        _write_status(ctx.run_dir, phase=f"sweep {group}", steps_total=len(lrs))
        t0 = time.perf_counter()

        def on_step(k, row, _g=group):
            if k % 20 == 0:
                _write_status(ctx.run_dir, phase=f"sweep {_g}", step=k, lr=row["lr"],
                              elapsed_seconds=time.perf_counter() - t_start)

        rows, summary = run_sweep(sweep.step_fn(group), lrs, on_step=on_step, curve=curve)
        seconds = time.perf_counter() - t0
        secs = [r["seconds"] for r in rows]
        if first_step_s is None:
            first_step_s, secs = secs[0], secs[1:]   # the first step of the test traces the step function
        step_seconds += secs
        fixed_main = None if group == "main" else (sweep.frozen_lr if frozen else sweep.lr_main0)
        fixed_ind = None if group == "indicator" else (sweep.frozen_lr if frozen else sweep.lr_ind0)
        summary.update(seconds=seconds, sec_per_step=float(np.median(secs)) if secs else None,
                       fixed_lr_main=fixed_main, fixed_lr_indicator=fixed_ind)
        if v3 and "lower_k" not in summary["band"]:
            # the v2 curve under --other-group frozen: the edges' step indices, for the v3 band rule
            band = summary["band"]
            band["lower_k"] = summary["k_min"] if band.get("lower") is not None else None
            band["upper_k"] = (summary["k_diverge"] if band.get("upper") is not None
                               and not band.get("upper_censored") else None)
        if evaluate:
            esecs = [r["eval_seconds"] for r in rows]
            if first_eval_s is None:
                first_eval_s, esecs = esecs[0], esecs[1:]   # the first evaluation traces the evaluation function
            eval_seconds += esecs
            k_min = summary.get("k_min")
            summary.update(sec_per_eval=float(np.median(esecs)) if esecs else None,
                           ind_logit_move_at_min=rows[k_min]["ind_logit_move"] if k_min is not None else None,
                           k_configured_indicator=k_configured_ind,
                           ind_logit_move_at_configured=(rows[k_configured_ind]["ind_logit_move"]
                                                         if k_configured_ind is not None
                                                         and k_configured_ind < len(rows) else None))
        if frozen:
            check = sweep.frozen_check(group, start)
            summary.update(frozen_group_unchanged=check["unchanged"], frozen_check=check)
            if not check["unchanged"]:
                _mark_frozen_moved(summary)
                logger.warning("lr-range %s: the frozen %s group moved during the sweep (%s): status frozen_moved",
                               group, check["group"], check)
        smoothed = summary.pop("smoothed")
        for r, s in zip(rows, smoothed):
            r["smoothed"] = s
            rows_all.append({"group": group, **r})
        out_groups[group] = summary
        logger.info("lr-range %s: %s, %d steps, lr_at_min %s, lr_diverge %s, band %s", group, summary["status"],
                    summary["steps"], summary["lr_at_min"], summary["lr_diverge"], summary["band"])
    med = float(np.median(step_seconds)) if step_seconds else None
    timing.update(first_step_s=first_step_s, trace_s=(first_step_s - med) if first_step_s is not None and med else None,
                  sec_per_step=med,
                  sweep_s={g: out_groups[g].get("seconds") for g in out_groups if "seconds" in out_groups[g]})
    if evaluate:
        emed = float(np.median(eval_seconds)) if eval_seconds else None
        timing.update(first_eval_s=first_eval_s, sec_per_eval=emed,
                      eval_trace_s=(first_eval_s - emed) if first_eval_s is not None and emed else None)
    timing["gpu_part_s"] = timing["build_s"] + timing["calib_s"] + sum(v for v in timing["sweep_s"].values() if v)
    timing["total_s"] = time.perf_counter() - t_start

    sweep_block: Dict[str, Any] = {"lr_lo": float(lr_lo), "lr_hi": float(lr_hi), "steps_per_decade": int(steps_per_decade),
                                   "beta": BETA, "diverge_rise": DIVERGE_RISE, "min_descent": MIN_DESCENT,
                                   "lower_divisor": LOWER_DIVISOR, "upper_divisor": UPPER_DIVISOR}
    if v3:
        sweep_block.update(other_group=other_group, curve=curve, deterministic_gru=bool(cfg.DETERMINISTIC_GRU))
    summary_doc = {
        "kind": "lr_range", "version": VERSION, "spec": SPEC_V3_PATH if v3 else SPEC_PATH,
        "spec_sha256": spec_v3_sha256() if v3 else spec_sha256(),
        "run_id": ctx.run_id, "config_label": config_label, "identity": preflight.lr_band_identity(requested),
        "layout": {**_layout_record(cfg), "n_train": int(arrays[0].shape[0]), "batch": sweep.batch},
        "seed": seed, "calibrated": bool(calibrate),
        "sweep": sweep_block,
        "configured": {"lr_main": sweep.lr_main0, "lr_indicator": sweep.lr_ind0,
                       "INDICATOR_LR_MULT": float(cfg.INDICATOR_LR_MULT), "GRAD_CLIP_NORM": float(cfg.GRAD_CLIP_NORM or 0.0),
                       "BATCH_SIZE": int(cfg.BATCH_SIZE)},
        "groups": out_groups,
        "timing": timing,
        "preflight": {"passed": pf.get("passed"), "warnings": pf.get("warnings"),
                      "census": (pf.get("census") or {}).get("status"), "lr_band": (pf.get("lr_band") or {}).get("status")},
    }
    columns = CURVE_COLUMNS_EVAL if evaluate else CURVE_COLUMNS
    with open(ctx.path(CURVE_FILE), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for r in rows_all:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})
    ctx.path(SUMMARY_FILE).write_text(json.dumps(_plain(summary_doc), indent=2, allow_nan=False), encoding="utf-8")
    _write_status(ctx.run_dir, done=True, phase="done", step=None, lr=None, elapsed_seconds=timing["total_s"],
                  sec_per_step=timing["sec_per_step"],
                  steps_run={g: out_groups[g].get("steps") for g in out_groups},
                  **{f"{g}_status": out_groups[g].get("status") for g in out_groups})
    tf.keras.backend.clear_session()
    return {**summary_doc, "run_dir": str(ctx.run_dir)}


def run_range_tests(cfg: Config, *, data_ends: Optional[Sequence[Optional[str]]] = None,
                    seeds: Optional[Sequence[int]] = None, pair_seeds: bool = False, **kw: Any) -> List[Dict[str, Any]]:
    """:func:`range_test` for every (slice, seed), slices outer, sharing one data cache; ``pair_seeds``: the i-th
    slice with the i-th seed only (v3 SPEC section 7: seed i on slice i; the counts must match). Every slice is checked
    by the DATA_END guard before the first test runs (a refused slice refuses all)."""
    data_ends = list(data_ends) if data_ends else [cfg.DATA_END]
    seeds = [int(s) for s in seeds] if seeds else [int(cfg.SEED)]
    if pair_seeds:
        if len(data_ends) != len(seeds):
            raise ValueError(f"--pair-seeds pairs the i-th slice with the i-th seed: {len(data_ends)} slice(s) and "
                             f"{len(seeds)} seed(s)")
        pairs = list(zip(data_ends, seeds))
    else:
        pairs = [(de, s) for de in data_ends for s in seeds]
    for de in data_ends:
        check_data_end(cfg.copy(DATA_END=de))
    cache: Dict[str, Any] = {}
    return [range_test(cfg, data_end=de, seed=s, cache=cache, check_slice=False, **kw) for de, s in pairs]


def read_summary(run_dir) -> Dict[str, Any]:
    return json.loads((Path(run_dir) / SUMMARY_FILE).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------ command line: the band
def _main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m neural_trade.experiments.lr_range",
                                 description="derive the frozen LR band file from range-test run directories "
                                             "(runs/experiments/lr_range_v2/SPEC.md section 5; --rule v3: "
                                             "runs/experiments/lr_range_v3/SPEC.md sections 5-6)")
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("band", help="one band entry per configuration from the lr_range.json of each run directory")
    b.add_argument("run_dirs", nargs="+")
    b.add_argument("--out", default=None, help="write the band file here (refused over a measured one); "
                                               "default: print it")
    b.add_argument("--label", default=None, help="the entry's label (default: the config path the tests recorded)")
    b.add_argument("--force", action="store_true", help="overwrite a measured file (a frozen file: only on purpose)")
    b.add_argument("--rule", choices=BAND_RULES, default="v2",
                   help="v2 (default): the median of each edge (configs/lr_bands_v1.yaml); v3: the order-statistic "
                        "bounds of one configuration's tests, one per slice, at least 6 (configs/lr_bands_v2.yaml)")
    args = ap.parse_args(argv)
    dirs = [Path(d) for d in args.run_dirs if (Path(d) / SUMMARY_FILE).exists()]
    if not dirs:
        ap.error("no run directory with an lr_range.json")
    if args.rule == "v3":
        try:
            entry = derive_band_v3([read_summary(d) for d in dirs], label=args.label)
            if args.out:
                path = write_band_file_v3([entry], Path(args.out), force=args.force)
                sys.stdout.write(f"{path}: 1 v3 band from {len(dirs)} range test(s)\n")
            else:
                import yaml
                sys.stdout.write(yaml.safe_dump({"bands": [entry]}, sort_keys=False))
        except (ValueError, FileExistsError) as exc:
            sys.stderr.write(f"band --rule v3 refused: {exc}\n")
            return 2
        return 0
    by_identity: Dict[str, List[Dict[str, Any]]] = {}
    for d in dirs:
        s = read_summary(d)
        by_identity.setdefault(str(s["identity"]), []).append(s)
    entries = [derive_band(group, label=args.label if len(by_identity) == 1 else None)
               for _ident, group in sorted(by_identity.items())]
    if args.out:
        path = write_band_file(entries, Path(args.out), force=args.force)
        sys.stdout.write(f"{path}: {len(entries)} band(s) from {len(dirs)} range test(s)\n")
    else:
        import yaml
        sys.stdout.write(yaml.safe_dump({"bands": entries}, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
