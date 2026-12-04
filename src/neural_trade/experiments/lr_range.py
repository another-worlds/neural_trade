"""The learning-rate range test (NT-329, D-074 point 3): ``neural-trade lr-range CONFIG``.

Every rule here is pre-registered in ``runs/experiments/lr_range_v2/SPEC.md`` (committed alone before the code read it;
it supersedes ``lr_range_v1`` before any real run, changing only the lower-edge rule); the constants below are that
SPEC's numbers.

    neural-trade lr-range configs/default.yaml --set CSV_PATH=Bitcoin_BTCUSDT.csv \\
        --data-end 2021-05-19T23:00:00 --seeds 0 1 2 [--groups main indicator] [--runs-dir runs]
    python -m neural_trade.experiments.lr_range band <run dirs> --out configs/lr_bands_v1.yaml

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
one configuration (an edge given by fewer than half of them is null, a lower one flagged ``lower_censored``), and ``band`` writes the frozen file ``configs/lr_bands_v1.yaml`` that the preflight's LR-band check
reads (``training.preflight.check_lr_band``).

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
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from neural_trade.core.config import Config

logger = logging.getLogger(__name__)

#: the pre-registered rules (runs/experiments/lr_range_v2/SPEC.md; v1 is superseded before any real run)
SPEC_PATH = "runs/experiments/lr_range_v2/SPEC.md"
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
    # diagnostic only (not used for the band): the most negative slope of s against log10(lr), 1 <= k <= k_min
    steepest, best = None, 0.0
    for k in range(1, (k_min or 0) + 1):
        a, b = tracker.smoothed[k - 1], tracker.smoothed[k]
        if a is None or b is None:
            continue
        slope = (b - a) / (math.log10(lrs[k]) - math.log10(lrs[k - 1]))
        if slope < best:
            steepest, best = lrs[k], slope
    out["lr_steepest"] = steepest
    out["band"] = _band_of(status, out["lr_at_min"], out["lr_diverge"], lrs[-1])
    out["smoothed"] = list(tracker.smoothed)
    return out


def run_sweep(step: Callable[[int, float], Mapping[str, Any]], lrs: Sequence[float], *, beta: float = BETA,
              rise: float = DIVERGE_RISE, on_step: Optional[Callable[[int, Mapping[str, Any]], None]] = None
              ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run ``step(k, lr)`` for ``k = 0, 1, ...`` until the curve diverges or the schedule ends. ``step`` returns
    ``{"loss": the step's loss, ...}``; its other keys become columns of the row. Returns ``(rows, summary)``: one
    row per step that ran (``step``, ``lr``, ``loss``, ``smoothed``, ``seconds`` and the step's own keys) and
    :func:`analyse_curve` of the losses."""
    tracker = CurveTracker(beta=beta, rise=rise)
    rows: List[Dict[str, Any]] = []
    for k, lr in enumerate(lrs):
        t0 = time.perf_counter()
        out = dict(step(k, float(lr)))
        seconds = time.perf_counter() - t0
        loss = float(out.pop("loss"))
        diverged = tracker.add(loss)
        rows.append({"step": k, "lr": float(lr), "loss": loss, "smoothed": tracker.smoothed[-1],
                     "seconds": seconds, **out})
        if on_step is not None:
            on_step(k, rows[-1])
        if diverged:
            break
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


def derive_band(summaries: Sequence[Mapping[str, Any]], *, label: Optional[str] = None) -> Dict[str, Any]:
    """One band-file entry from the ``lr_range.json`` summaries of one configuration's range tests (SPEC section 6:
    3 slices x 3 seeds). Refuses summaries of different configurations (identities) or different sweep settings."""
    if not summaries:
        raise ValueError("no range test to derive a band from")
    idents = sorted({str(s["identity"]) for s in summaries})
    if len(idents) != 1:
        raise ValueError(f"the tests measure {len(idents)} different configurations ({', '.join(idents)}); a band "
                         f"entry is one configuration's")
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


def write_band_file(entries: Sequence[Mapping[str, Any]], out: Path, *, force: bool = False) -> Path:
    """Write the frozen band file (status: measured). A file already measured is never overwritten (D-064: a change
    is a new version) unless ``force``; a placeholder is replaced."""
    import yaml

    out = Path(out)
    if out.exists() and not force:
        try:
            current = yaml.safe_load(out.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            current = {}
        if isinstance(current, Mapping) and current.get("status") == "measured":
            raise FileExistsError(f"{out} is a measured band file and is frozen (D-064); write a new version instead")
    doc = {"version": VERSION, "status": "measured", "spec": SPEC_PATH, "spec_sha256": spec_sha256(),
           "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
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


class _ModelSweep:
    """One range test's model, built once: every sweep restarts it from the same state (the weights after the fits
    and the calibration pass, the optimizers' initial variables, the seeded noise streams, the same batches) and runs
    the configured ``train_step`` through one traced function."""

    def __init__(self, cfg: Config, model, pair, arrays: Tuple[np.ndarray, ...], seed: int, n_steps: int):
        import tensorflow as tf

        self.tf, self.cfg, self.model, self.pair, self.seed = tf, cfg, model, pair, int(seed)
        self.x, self.y, self.lc, self.ext = arrays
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

    def _step_graph(self, x, y, lc, ext):
        m = self.model
        # the step's own loss and pre-clip group norms: the accumulators restart before the step
        m._step_means["loss"].reset_state()
        m._grad_health["grad_norm_max_main"].reset_state()
        m._grad_health["grad_norm_max_indicator"].reset_state()
        logs = m.train_step((x, y, lc, ext))
        return (logs["loss"], m._grad_health["grad_norm_max_main"].result(),
                m._grad_health["grad_norm_max_indicator"].result())

    def reset(self) -> None:
        from neural_trade.training.reset import reset_stateful_rngs

        self.model.set_weights(self._weights0)
        restore_optimizer(self._opt0)
        reset_stateful_rngs(self.model, self.seed)

    def step_fn(self, group: str) -> Callable[[int, float], Dict[str, Any]]:
        tf = self.tf

        def step(k: int, lr: float) -> Dict[str, Any]:
            lr_main = lr if group == "main" else self.lr_main0
            lr_ind = lr if group == "indicator" else self.lr_ind0
            self.pair.main.learning_rate = lr_main
            self.pair.indicator.learning_rate = lr_ind
            idx = self._batches[k]
            loss, g_main, g_ind = self._fn(tf.constant(self.x[idx]), tf.constant(self.y[idx]),
                                           tf.constant(self.lc[idx]), tf.constant(self.ext[idx]))
            return {"loss": float(loss), "lr_main": lr_main, "lr_indicator": lr_ind,
                    "grad_norm_main": float(g_main), "grad_norm_indicator": float(g_ind)}
        return step


def _training_arrays(train_ds) -> Tuple[np.ndarray, ...]:
    """The training block's windows, scaled targets, last closes and past deltas, read from the screen path's
    ``train_ds`` (one pass; its order does not matter, the sweep draws its own batches)."""
    parts: List[List[np.ndarray]] = [[], [], [], []]
    for batch in train_ds:
        for i, t in enumerate(batch):
            parts[i].append(np.asarray(t))
    return tuple(np.concatenate(p).astype("float32") for p in parts)


def range_test(cfg: Config, *, data_end: Optional[str] = None, seed: Optional[int] = None,
               groups: Sequence[str] = GROUPS, calibrate: bool = True, runs_dir="runs", name: Optional[str] = None,
               tags: Sequence[str] = (), lr_lo: float = LR_LO, lr_hi: float = LR_HI,
               steps_per_decade: int = STEPS_PER_DECADE, config_label: Optional[str] = None,
               cache: Optional[Dict[str, Any]] = None, check_slice: bool = True) -> Dict[str, Any]:
    """One range test of ``cfg`` (already on the screen layout: :func:`screen_layout_config`) at the slice
    ``data_end`` (else ``cfg.DATA_END``) and ``seed`` (else ``cfg.SEED``): a run directory with the sweeps of
    ``groups``. Returns the summary written to ``lr_range.json`` (with ``run_dir``). Raises
    ``InvalidConfigurationError`` (``ScreenError``) for a refused slice before anything is written, and
    ``PreflightError`` when the preflight blocks (the run directory then holds ``preflight.json`` and a status that
    says so). ``check_slice=False``: the caller already ran the slice guard (:func:`run_range_tests`)."""
    import tensorflow as tf

    from neural_trade.experiments.run_context import RunContext
    from neural_trade.experiments.screen import _fit_direction_skip, _fit_trunk_norm, _prepare_trial_data
    from neural_trade.registries import load_all
    from neural_trade.registries.models import Models
    from neural_trade.training import preflight
    from neural_trade.training.custom_model import CustomTrainModel
    from neural_trade.training.lambda_calibration import calibrate_loss_weights
    from neural_trade.training.lambdas import ablate
    from neural_trade.training.optim import build_optimizers
    from neural_trade.training.reset import reset_stateful_rngs, seeded_stochastic_layers
    from neural_trade.utils.seeding import seed_everything, set_arithmetic_rewrite

    t_start = time.perf_counter()
    groups = list(dict.fromkeys(groups))
    unknown = [g for g in groups if g not in GROUPS]
    if unknown or not groups:
        raise ValueError(f"groups must be a non-empty subset of {GROUPS}, got {list(groups)}")
    lrs = lr_schedule(lr_lo, lr_hi, steps_per_decade)
    seed = int(cfg.SEED if seed is None else seed)
    # the screen layout forces seeded stochastic layers (RUNBOOK "Screen mode"): every sweep restarts its noise
    cfg = cfg.copy(DATA_END=data_end if data_end is not None else cfg.DATA_END, SEEDED_STOCHASTIC_LAYERS=True)
    load_all(cfg, plugins_dir=getattr(cfg, "PLUGINS_DIR", None), strict=False)
    if check_slice:
        check_data_end(cfg)
    cache = {} if cache is None else cache
    meta = {"lr_range": {"spec": SPEC_PATH, "config": config_label, "groups": groups, "data_end": cfg.DATA_END}}
    ctx = RunContext.create(cfg, root=runs_dir, seed=seed, tags=["lr_range", *tags],
                            name=name or f"lr-range-{_slug(cfg.DATA_END)}-s{seed}", meta=meta)
    cfg = ctx.config
    requested = preflight.requested_of(cfg)     # the configuration as requested, before anything is built (NT-325)
    _write_status(ctx.run_dir, run_id=ctx.run_id, kind="lr_range", done=False, phase="data", error=None)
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
    sweep = _ModelSweep(cfg, model, pair, arrays, seed, len(lrs))
    rows_all: List[Dict[str, Any]] = []
    out_groups: Dict[str, Any] = {}
    step_seconds: List[float] = []
    first_step_s: Optional[float] = None
    for group in GROUPS:
        if group not in groups:
            continue
        if group == "indicator" and not sweep.ind_vars:
            out_groups[group] = {"status": "not_run", "reason": "the model has no trainable indicator variable "
                                 "(FREEZE_INDICATOR_PERIODS, or no learnable indicators)"}
            continue
        sweep.reset()
        _write_status(ctx.run_dir, phase=f"sweep {group}", steps_total=len(lrs))
        t0 = time.perf_counter()

        def on_step(k, row, _g=group):
            if k % 20 == 0:
                _write_status(ctx.run_dir, phase=f"sweep {_g}", step=k, lr=row["lr"],
                              elapsed_seconds=time.perf_counter() - t_start)

        rows, summary = run_sweep(sweep.step_fn(group), lrs, on_step=on_step)
        seconds = time.perf_counter() - t0
        secs = [r["seconds"] for r in rows]
        if first_step_s is None:
            first_step_s, secs = secs[0], secs[1:]   # the first step of the test traces the step function
        step_seconds += secs
        summary.update(seconds=seconds, sec_per_step=float(np.median(secs)) if secs else None,
                       fixed_lr_main=None if group == "main" else sweep.lr_main0,
                       fixed_lr_indicator=None if group == "indicator" else sweep.lr_ind0)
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
    timing["gpu_part_s"] = timing["build_s"] + timing["calib_s"] + sum(v for v in timing["sweep_s"].values() if v)
    timing["total_s"] = time.perf_counter() - t_start

    summary_doc = {
        "kind": "lr_range", "version": VERSION, "spec": SPEC_PATH, "spec_sha256": spec_sha256(),
        "run_id": ctx.run_id, "config_label": config_label, "identity": preflight.lr_band_identity(requested),
        "layout": {**_layout_record(cfg), "n_train": int(arrays[0].shape[0]), "batch": sweep.batch},
        "seed": seed, "calibrated": bool(calibrate),
        "sweep": {"lr_lo": float(lr_lo), "lr_hi": float(lr_hi), "steps_per_decade": int(steps_per_decade),
                  "beta": BETA, "diverge_rise": DIVERGE_RISE, "min_descent": MIN_DESCENT,
                  "lower_divisor": LOWER_DIVISOR, "upper_divisor": UPPER_DIVISOR},
        "configured": {"lr_main": sweep.lr_main0, "lr_indicator": sweep.lr_ind0,
                       "INDICATOR_LR_MULT": float(cfg.INDICATOR_LR_MULT), "GRAD_CLIP_NORM": float(cfg.GRAD_CLIP_NORM or 0.0),
                       "BATCH_SIZE": int(cfg.BATCH_SIZE)},
        "groups": out_groups,
        "timing": timing,
        "preflight": {"passed": pf.get("passed"), "warnings": pf.get("warnings"),
                      "census": (pf.get("census") or {}).get("status"), "lr_band": (pf.get("lr_band") or {}).get("status")},
    }
    with open(ctx.path(CURVE_FILE), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(CURVE_COLUMNS), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for r in rows_all:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in CURVE_COLUMNS})
    ctx.path(SUMMARY_FILE).write_text(json.dumps(_plain(summary_doc), indent=2, allow_nan=False), encoding="utf-8")
    _write_status(ctx.run_dir, done=True, phase="done", step=None, lr=None, elapsed_seconds=timing["total_s"],
                  sec_per_step=timing["sec_per_step"],
                  steps_run={g: out_groups[g].get("steps") for g in out_groups},
                  **{f"{g}_status": out_groups[g].get("status") for g in out_groups})
    tf.keras.backend.clear_session()
    return {**summary_doc, "run_dir": str(ctx.run_dir)}


def run_range_tests(cfg: Config, *, data_ends: Optional[Sequence[Optional[str]]] = None,
                    seeds: Optional[Sequence[int]] = None, **kw: Any) -> List[Dict[str, Any]]:
    """:func:`range_test` for every (slice, seed), slices outer, sharing one data cache. Every slice is checked by
    the DATA_END guard before the first test runs (a refused slice refuses all)."""
    data_ends = list(data_ends) if data_ends else [cfg.DATA_END]
    seeds = [int(s) for s in seeds] if seeds else [int(cfg.SEED)]
    for de in data_ends:
        check_data_end(cfg.copy(DATA_END=de))
    cache: Dict[str, Any] = {}
    return [range_test(cfg, data_end=de, seed=s, cache=cache, check_slice=False, **kw)
            for de in data_ends for s in seeds]


def read_summary(run_dir) -> Dict[str, Any]:
    return json.loads((Path(run_dir) / SUMMARY_FILE).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------ command line: the band
def _main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m neural_trade.experiments.lr_range",
                                 description="derive the frozen LR band file from range-test run directories "
                                             "(runs/experiments/lr_range_v2/SPEC.md section 5)")
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("band", help="one band entry per configuration from the lr_range.json of each run directory")
    b.add_argument("run_dirs", nargs="+")
    b.add_argument("--out", default=None, help="write the band file here (refused over a measured one); "
                                               "default: print it")
    b.add_argument("--label", default=None, help="the entry's label (default: the config path the tests recorded)")
    b.add_argument("--force", action="store_true", help="overwrite a measured file (a frozen file: only on purpose)")
    args = ap.parse_args(argv)
    dirs = [Path(d) for d in args.run_dirs if (Path(d) / SUMMARY_FILE).exists()]
    if not dirs:
        ap.error("no run directory with an lr_range.json")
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
