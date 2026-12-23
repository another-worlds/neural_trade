"""Training callbacks (moved from model.py in B10; the Callbacks registry arrives in B11).

NT-027: the builders at the bottom of this module register themselves with ``Callbacks.register``
(the registry class is imported here, not the other way around) so that ``registries/callbacks.py``
no longer has to import ``neural_trade.training`` to populate it; it now populates the registry
with ``Callbacks.auto_discover()``, the project's existing dynamic-import discovery mechanism
(``BaseRegistry.auto_discover``), which is not a static import and so is not part of the
subpackage import graph the layering test checks.
"""
from __future__ import annotations

import logging

import time
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import callbacks
from tqdm import tqdm

from neural_trade.core.config import epoch_select_key
from neural_trade.registries.callbacks import Callbacks
from neural_trade.training.lambdas import _LAMBDA_VARIABLE_KEYS

logger = logging.getLogger(__name__)


class TqdmCallback(callbacks.Callback):
    """Custom callback to show tqdm progress bar during training."""

    def __init__(self):
        super().__init__()
        self.epoch_bar = None
        self.batch_bar = None
        self.start_time = None

    def on_train_begin(self, logs=None):
        self.start_time = time.time()
        self.epoch_bar = tqdm(total=self.params['epochs'], desc='Training Progress', unit='epoch')

    def on_epoch_begin(self, epoch, logs=None):
        self.batch_bar = tqdm(total=self.params['steps'], desc=f'Epoch {epoch+1}', unit='batch', leave=False)

    def on_batch_end(self, batch, logs=None):
        if self.batch_bar:
            self.batch_bar.update(1)

    def on_epoch_end(self, epoch, logs=None):
        if self.batch_bar:
            self.batch_bar.close()
        if self.epoch_bar:
            # Update with current metrics
            elapsed_time = time.time() - self.start_time
            logs_str = ""
            if logs:
                metrics = ['loss', 'val_loss', 'val_f1', 'val_dir_acc']
                log_items = [f"{k}={v:.4f}" for k, v in logs.items() if k in metrics and v is not None]
                logs_str = " | " + " ".join(log_items) if log_items else ""

            self.epoch_bar.set_postfix_str(f"Time: {elapsed_time:.1f}s{logs_str}")
            self.epoch_bar.update(1)

    def on_train_end(self, logs=None):
        if self.epoch_bar:
            total_time = time.time() - self.start_time
            self.epoch_bar.set_postfix_str(f"Completed in {total_time:.1f}s")
            self.epoch_bar.close()


class ParamsLogger(tf.keras.callbacks.Callback):
    """
    Enhanced ParamsLogger for tracking learnable indicator parameters per epoch.

    Features:
    - Logs all 30+ learnable indicator parameters at each epoch
    - Writes CSV after each epoch (immediate feedback)
    - Tracks parameter change rates for convergence detection
    - Detects drift vs convergence patterns
    """
    def __init__(self, layer, out_csv='indicator_params_history.csv'):
        super().__init__()
        self.layer = layer
        self.out_csv = out_csv
        self.rows = []
        self.prev_params = None
        self.prev_epoch = -1
        self.convergence_window = 5  # epochs for convergence detection

    # Prefixes that identify actual indicator parameters vs. Keras log scalars
    _INDICATOR_PREFIXES = ('ma_period_', 'macd_', 'rsi_period_', 'bb_period_')

    def _is_indicator_key(self, key):
        return any(key.startswith(p) for p in self._INDICATOR_PREFIXES)

    def _calculate_param_changes(self, current_params):
        """Calculate per-parameter change rates for convergence detection.

        Only computes changes for actual learnable indicator parameters
        (ma_period_*, macd_*, rsi_period_*, bb_period_*).  Keras log scalars
        like log_loss / log_val_loss are intentionally excluded to avoid them
        contaminating the convergence signal.
        """
        if self.prev_params is None:
            return None

        changes = {}
        for key in current_params:
            if not self._is_indicator_key(key):
                continue  # skip log_*, epoch, timestamp, convergence_*, etc.
            if key in self.prev_params:
                try:
                    prev_val = float(self.prev_params[key])
                    curr_val = float(current_params[key])
                    if abs(prev_val) > 1e-6:
                        change_pct = abs(curr_val - prev_val) / abs(prev_val) * 100.0
                    else:
                        change_pct = abs(curr_val - prev_val) * 100.0
                    changes[f'change_{key}'] = float(change_pct)
                except (ValueError, TypeError):
                    pass
        return changes if changes else {}

    def _detect_convergence(self, rows_window):
        """
        Detect convergence vs drift patterns over recent epochs.

        Computes a per-epoch mean-change series across indicator params only,
        then fits a linear slope.  The slope direction distinguishes true
        convergence (slope < 0, params decelerating) from a plateau (slope ~0,
        params already small) and drift (slope > 0, params accelerating).

        Returns dict with:
          convergence_score     — 0-1, grounded at 3%/epoch = 0 (fully active)
          mean_param_change_pct — mean indicator-param % change in latest epoch
          std_param_change_pct  — std of individual param changes in latest epoch
          slope_pct_per_epoch   — linear trend of mean_change over the window
                                  (negative = converging, positive = drifting)
        """
        if len(rows_window) < 2:
            return None

        # Only look at indicator-parameter change keys (change_ma_period_*, etc.)
        indicator_change_keys = [
            k for k in rows_window[0].keys()
            if k.startswith('change_') and self._is_indicator_key(k[len('change_'):])
        ]
        if not indicator_change_keys:
            return None

        # Build per-epoch mean-change series  [epoch_i_mean, epoch_i+1_mean, ...]
        epoch_means = []
        for row in rows_window:
            vals = [row[k] for k in indicator_change_keys if k in row and row[k] is not None]
            if vals:
                epoch_means.append(np.mean(vals))

        if not epoch_means:
            return None

        current_mean = float(epoch_means[-1])
        current_std  = float(np.std(
            [rows_window[-1].get(k, 0.0) for k in indicator_change_keys
             if rows_window[-1].get(k) is not None]
        ))

        # Linear slope over the window (units: %/epoch)
        if len(epoch_means) >= 2:
            n = len(epoch_means)
            xs = np.arange(n, dtype=float)
            slope = float(np.polyfit(xs, epoch_means, 1)[0])
        else:
            slope = 0.0

        # Score: grounded so that 3% mean change = score 0 (fully active),
        # < 0.5% = score >= 0.83 (converged territory)
        # NaN must not read as "converged": Python's min(1.0, nan) returns 1.0.
        convergence_score = (float('nan') if not np.isfinite(current_mean)
                             else max(0.0, min(1.0, 1.0 - (current_mean / 3.0))))

        return {
            'convergence_score':     float(convergence_score),
            'mean_param_change_pct': current_mean,
            'std_param_change_pct':  current_std,
            'slope_pct_per_epoch':   slope,
        }

    def on_epoch_end(self, epoch, logs=None):
        """Enhanced to include immediate CSV writes and convergence tracking."""
        try:
            params = self.layer.get_learned_parameters()
        except Exception:
            params = {}
            try:
                getp = getattr(self.layer, 'get_learned_parameters', None)
                if callable(getp):
                    params = getp()
            except Exception:
                params = {}

        # Ensure all values are floats
        params = {k: (float(v) if v is not None else None) for k, v in (params or {}).items()}

        # Add epoch and timestamp
        params['epoch'] = int(epoch)
        import datetime
        params['timestamp'] = datetime.datetime.now().isoformat()

        # Calculate parameter changes if we have previous data
        changes = self._calculate_param_changes(params)
        if changes:
            params.update(changes)

        # Detect convergence if we have enough window
        if len(self.rows) >= self.convergence_window:
            window = self.rows[-(self.convergence_window-1):] + [params]
            convergence_info = self._detect_convergence(window)
            if convergence_info:
                params.update(convergence_info)

        # Add training metrics if available
        if logs:
            for k, v in logs.items():
                try:
                    params[f'log_{k}'] = float(v)
                except Exception:
                    params[f'log_{k}'] = v

        self.rows.append(params)
        self.prev_params = params.copy()

        # Write CSV immediately after each epoch (per-epoch tracking)
        if self.rows:
            try:
                pd.DataFrame(self.rows).to_csv(self.out_csv, index=False)
            except OSError as exc:  # e.g. the CSV is open in Excel: never abort training over telemetry
                warnings.warn(f"ParamsLogger: could not write {self.out_csv}: {exc}", stacklevel=2)

            # Log convergence status periodically (every 5 epochs)
            if epoch % 5 == 0 or epoch < 3:
                if 'convergence_score' in params:
                    conv_score  = params['convergence_score']
                    mean_change = params['mean_param_change_pct']
                    slope       = params.get('slope_pct_per_epoch', 0.0)
                    # Status derived from both magnitude AND trend direction
                    if mean_change < 0.5:
                        status = "converged"
                    elif slope < -0.3:
                        status = "converging"
                    elif slope > 0.3:
                        status = "drifting"
                    else:
                        status = "plateau"
                    logger.info(f"Epoch {epoch}: Params {status} "
                          f"(score={conv_score:.3f}, mean={mean_change:.2f}%, "
                          f"slope={slope:+.2f}%/ep)")
                elif epoch < 3:
                    logger.info(f"Epoch {epoch}: Indicator params logged to {self.out_csv}")

    def on_train_end(self, logs=None):
        """Final summary and stats."""
        if self.rows:
            logger.info("\n=== Indicator Learning Summary ===")
            logger.info(f"Total epochs tracked: {len(self.rows)}")
            logger.info(f"Parameters logged per epoch: ~{len(self.rows[0])}")
            logger.info(f"CSV saved to: {self.out_csv}")

            # Calculate final convergence metrics
            if len(self.rows) > 1:
                recent_window = self.rows[-min(10, len(self.rows)):]
                convergence_info = self._detect_convergence(recent_window)
                if convergence_info:
                    slope = convergence_info.get('slope_pct_per_epoch', 0.0)
                    logger.info(f"Final Convergence Score: {convergence_info['convergence_score']:.3f}")
                    logger.info(f"Final Mean Change:    {convergence_info['mean_param_change_pct']:.2f}%")
                    logger.info(f"Final Std Change:     {convergence_info['std_param_change_pct']:.2f}%")
                    logger.info(f"Final Slope:          {slope:+.2f}%/ep  "
                          f"({'decelerating' if slope < 0 else 'accelerating' if slope > 0 else 'flat'})")


# ============================================================================ B11: registry-built callbacks
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Dict, Optional  # noqa: E402


@dataclass
class TrainContext:
    """What a callback builder may need besides the config."""

    model: Any = None
    indicator_layer: Any = None
    run_dir: Optional[Path] = None
    run_id: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def path(self, name: str) -> str:
        """``name`` inside the run directory, or relative to the working directory (legacy)."""
        return str(Path(self.run_dir) / name) if self.run_dir else name


class LambdaScheduleCallback(callbacks.Callback):
    """Piecewise-constant loss-weight schedule: ``{"lambda_hd": {0: 0.0, 3: 0.1}, ...}``.

    At the start of each epoch every scheduled weight takes the value of the latest key <= epoch.
    The weights are tf.Variables, so the change applies without retracing.
    """

    def __init__(self, schedule: Dict[str, Dict[Any, float]]):
        super().__init__()
        known = [f"lambda_{k}" for k in _LAMBDA_VARIABLE_KEYS]
        unknown = [n for n in (schedule or {}) if n not in known]
        if unknown:  # on_epoch_begin assigns by name: a typo must not create an attribute (NT-141)
            raise KeyError(f"unknown loss weight(s) {unknown} in the schedule; known: {known}")
        self.schedule = {name: {int(k): float(v) for k, v in steps.items()}
                         for name, steps in (schedule or {}).items()}

    def on_epoch_begin(self, epoch, logs=None):
        for name, steps in self.schedule.items():
            due = [e for e in steps if e <= epoch]
            if due:
                setattr(self.model, name, steps[max(due)])


class MetricThresholdStop(callbacks.Callback):
    """Stop training when ``monitor`` crosses ``threshold`` (or is not finite) at an epoch end."""

    def __init__(self, monitor="loss", threshold=float("inf"), mode="max"):
        super().__init__()
        self.monitor, self.threshold, self.mode = monitor, float(threshold), mode
        self.stopped_epoch = None

    def on_epoch_end(self, epoch, logs=None):
        v = (logs or {}).get(self.monitor)
        if v is None:
            return
        crossed = (not np.isfinite(v)) or (v > self.threshold if self.mode == "max" else v < self.threshold)
        if crossed:
            self.stopped_epoch = epoch
            self.model.stop_training = True


class ProperScoresUnusable(RuntimeError):
    """The first epoch of an ``EPOCH_SELECT_METRIC: proper_scores`` run cannot normalise the score (NT-103)."""


#: The validation mask counters (losses.functions._finite_or_zero, logged as ``val_masked_<term>``) whose firing makes
#: an epoch's val_dir_loss or val_crps_loss something other than the proper score of the model's own forecasts: a
#: non-finite head replaced by a fallback (price 0, P(up) 0.5, variance 1), a non-finite per-horizon direction loss
#: replaced by 0, a non-finite CRPS sum masked. Healthy runs log 0 for all of them (the golden records).
PROPER_SCORE_MASKS = ("val_masked_head_price_", "val_masked_head_dir_", "val_masked_head_var_",
                      "val_masked_dir_loss", "val_masked_crps_loss")


def _log_value(v):
    """A logged number as a float; None when it is absent or not a number."""
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _fired(count) -> bool:
    """Whether a logged mask counter says its mask fired: above 0, or not finite (which should not happen, and is
    counted as fired, as experiments.screen._masked_steps does)."""
    c = _log_value(count)
    return c is not None and (not np.isfinite(c) or c > 0.0)


#: NT-481: every validation mask counter (``val_masked_<term>``, losses.functions.mask_term_names). One that fired means
#: the epoch's validation pass replaced a non-finite value (a head by its fallback, a term or the total by 0), so its
#: val_loss is not the loss of the model's own forecasts and can read low. Healthy runs log 0 for all of them: none
#: fired in any of the 368 stored runs that log them (runs/impl_logs/nt-481/masked_epochs.txt).
VALIDATION_MASKS = ("val_masked_",)


def masked_validation(logs) -> dict:
    """The validation mask counters that fired in one epoch's logs (NT-481): ``{name: logged value}``, empty for an
    epoch whose validation pass masked nothing."""
    return {k: v for k, v in (logs or {}).items() if str(k).startswith(VALIDATION_MASKS) and _fired(v)}


def masked_validation_epochs(history) -> list:
    """The 1-based epochs of a Keras ``History`` whose validation pass masked a value (NT-481, :func:`masked_validation`
    on each epoch's logged counters)."""
    hist = getattr(history, "history", None) or {}
    keys = [k for k in hist if str(k).startswith(VALIDATION_MASKS)]
    n = max((len(hist[k] or []) for k in hist), default=0)
    return [e + 1 for e in range(n) if any(e < len(hist[k] or []) and _fired(hist[k][e]) for k in keys)]


def _masked_text(masked) -> str:
    return ", ".join(f"{k} = {_log_value(v):g}" for k, v in sorted(masked.items()))


class MaskAwareEarlyStopping(callbacks.EarlyStopping):
    """``EarlyStopping`` on val_loss for which an epoch whose validation pass masked a value is not eligible (NT-481).

    Such an epoch's val_loss reads as NaN to the stopper (:meth:`get_monitor_value`): it never becomes the best epoch,
    and patience counts it as "no improvement", as ``ProperScores`` already makes ``proper_scores`` do. An epoch
    without a mask (:func:`masked_validation`) passes through unchanged, so a run without a masked validation epoch
    stops, keeps and restores exactly what Keras's EarlyStopping does.

    When no epoch of the fit is eligible, it falls back to today's rule: the epoch with the lowest val_loss is the best
    one (kept, and restored when the stopper ends the run), and :attr:`fallback` is True. The trainer logs that and
    records it in status.json and artifacts/meta.json. :attr:`masked_epochs` lists the 0-based epochs it refused. The
    extra weight copies are made only on masked epochs while no epoch is eligible; nothing runs per step (D-018).
    """

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        self.masked_epochs = []
        self.fallback = False
        self._lowest_masked = (np.Inf, None, None)   # (val_loss, epoch, weights) while no epoch is eligible, else None

    def get_monitor_value(self, logs):
        value = super().get_monitor_value(logs)
        return float("nan") if value is not None and masked_validation(logs) else value

    def on_epoch_end(self, epoch, logs=None):
        masked = masked_validation(logs)
        if masked:
            self.masked_epochs.append(epoch)
            raw = _log_value((logs or {}).get(self.monitor))
            logger.warning("Epoch %d: the validation pass masked non-finite values (%s), so its %s %s is not eligible to "
                           "be served or checkpointed (NT-481)", epoch + 1, _masked_text(masked), self.monitor,
                           "n/a" if raw is None else f"{raw:.6g}")
            low = self._lowest_masked
            if low is not None and raw is not None and self.monitor_op(raw - self.min_delta, low[0]):
                self._lowest_masked = (raw, epoch, self.model.get_weights() if self.restore_best_weights else None)
        best_before = self.best
        super().on_epoch_end(epoch, logs)
        if self.best != best_before:              # Keras took this epoch as its best, so an epoch is eligible
            self._lowest_masked = None
        elif self.stopped_epoch == epoch > 0:     # it stopped the run with no eligible epoch: serve the lowest one
            self._fall_back(restore=True)

    def on_train_end(self, logs=None):
        self._fall_back(restore=False)            # the trainer restores best_weights when the stopper did not stop
        super().on_train_end(logs)

    def _fall_back(self, *, restore: bool):
        low, self._lowest_masked = self._lowest_masked, None
        if low is None or low[1] is None:         # an eligible epoch exists, or no epoch had a val_loss at all
            return
        self.fallback = True
        self.best, self.best_epoch = low[0], low[1]
        logger.warning("No epoch's validation pass was free of masked values: falling back to the lowest %s, epoch %d "
                       "(%.6g), a masked epoch (NT-481)", self.monitor, low[1] + 1, low[0])
        if self.restore_best_weights:
            self.best_weights = low[2]
            if restore:
                self.model.set_weights(low[2])


class MaskAwareModelCheckpoint(callbacks.ModelCheckpoint):
    """``ModelCheckpoint(save_best_only=True)`` on val_loss that does not save an epoch whose validation pass masked a
    value (NT-481), as :class:`MaskAwareEarlyStopping` does not serve one.

    Until the first eligible epoch it saves by today's rule (the lowest val_loss so far), so a run in which every
    epoch is masked still leaves the epoch the stopper falls back to. The first eligible epoch is saved whatever a
    masked epoch read before it, and from then on only eligible epochs compete. A run without a masked validation
    epoch saves exactly what Keras's ModelCheckpoint saves."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._initial_best = self.best
        self._eligible = False

    def _save_model(self, epoch, batch, logs):
        if batch is None and self.save_best_only:
            if masked_validation(logs):
                if self._eligible:            # NaN never improves the best: not saved
                    logs = dict(logs or {}, **{self.monitor: float("nan")})
            elif not self._eligible:
                current = _log_value((logs or {}).get(self.monitor))
                if current is not None and self.monitor_op(current, self._initial_best):
                    self._eligible, self.best = True, self._initial_best   # forget the masked epochs' saves
        return super()._save_model(epoch, batch, logs)


class ProperScores(callbacks.Callback):
    """Writes ``val_proper_scores`` into each epoch's logs (NT-103, D-053), for ``EPOCH_SELECT_METRIC: proper_scores``:

        val_proper_scores = val_dir_loss / val_dir_loss(first epoch) + val_crps_loss / val_crps_loss(first epoch)

    ``val_dir_loss`` is the validation mean of the direction BCE summed over the horizons, ``val_crps_loss`` that of the
    Gaussian CRPS, both before their loss weights (training.custom_model._update_diagnostics; Config.validate refuses
    the settings under which either is not a proper score). The first epoch of this ``fit`` scores exactly 2.

    The trainer puts it right after LearningRateInEffect, so EarlyStopping, model_checkpoint, the epoch logger, the
    monitor and History all read the value whatever Config.CALLBACKS lists and in whatever order. It reads only the
    epoch logs: no cost per training step (D-018).

    * The normaliser is fixed at the first epoch of each ``fit`` (reset in ``on_train_begin``, like EarlyStopping's
      ``best``) and never changes within it. A warm-started run (NT-049) normalises by its own first epoch, not by the
      run it started from; the first metrics.jsonl row holds both values.
    * A first epoch whose component is missing, not finite or not above 0, or whose validation pass masked a
      non-finite head or term (:data:`PROPER_SCORE_MASKS`), raises :class:`ProperScoresUnusable`: the run fails
      loudly instead of normalising by a wrong value.
    * A later epoch with such a mask, or without a component, scores NaN: it is never selected (NaN never improves
      EarlyStopping's or ModelCheckpoint's best), and its patience counts on.
    """

    KEY = "val_proper_scores"
    COMPONENTS = ("val_dir_loss", "val_crps_loss")

    def __init__(self):
        super().__init__()
        self.reference = None

    def on_train_begin(self, logs=None):
        self.reference = None

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        values = {k: _log_value(logs.get(k)) for k in self.COMPONENTS}
        masked = {k: v for k, v in logs.items() if k.startswith(PROPER_SCORE_MASKS) and _fired(v)}
        if self.reference is None:
            bad = [f"{k} = {logs[k]!r}" if k in logs else f"{k} is not in the epoch logs"
                   for k, v in values.items() if v is None or not np.isfinite(v) or v <= 0.0]
            if bad or masked:
                why = ("; ".join(bad) + " (it needs a finite value above 0)" if bad else
                       "its validation pass masked non-finite values ("
                       + ", ".join(f"{k} = {_log_value(v):g}" for k, v in sorted(masked.items()))
                       + "), so its val_dir_loss and val_crps_loss are not the proper scores of the model's forecasts")
                raise ProperScoresUnusable(
                    f"EPOCH_SELECT_METRIC 'proper_scores' (NT-103): the first epoch (epoch {epoch + 1}) cannot "
                    f"normalise val_proper_scores: {why}. Fix the run, or select on val_loss.")
            self.reference = dict(values)
        if masked or any(v is None for v in values.values()):
            logs[self.KEY] = float("nan")
        else:
            logs[self.KEY] = sum(values[k] / self.reference[k] for k in self.COMPONENTS)


# ---- builders registered in the Callbacks registry (imported above): f(config, context) -----
@Callbacks.register(name="csv_logger", tags=["logging", "default"])
def build_csv_logger(config, context):
    """Keras CSVLogger to training_log.csv inside the run directory.

    Skipped without one (NT-028, D-029): nothing reads a training_log.csv left in the process's
    working directory by a run that has no RunContext.
    """
    if context.run_dir is None:
        return []
    return callbacks.CSVLogger(context.path("training_log.csv"), append=True)


def _selection(config) -> dict:
    """What the stopper and the checkpoint monitor (NT-103): val_loss exactly as before, else the
    ``Config.EPOCH_SELECT_METRIC`` value's epoch-log key, minimised (:class:`ProperScores` writes it)."""
    key = epoch_select_key(config)
    return {"monitor": "val_loss"} if key == "val_loss" else {"monitor": key, "mode": "min"}


@Callbacks.register(name="early_stopping", tags=["regularization", "default"])
def build_early_stopping(config, context):
    """EarlyStopping on the selection metric (val_loss by default; ``Config.EPOCH_SELECT_METRIC``, NT-103),
    patience EARLY, keeping the best weights in memory.

    Keras 2.10 puts those weights back only when this callback stops training itself. When the run
    reaches EPOCHS (or is stopped from the notebook) ``train_and_evaluate`` restores them after
    ``fit`` (trainer._serve_best_weights), so the evaluated and bundled model is always the
    best epoch by that metric, among the epochs whose validation pass masked nothing (NT-481): on val_loss the
    stopper is :class:`MaskAwareEarlyStopping`; ``proper_scores`` already scores such an epoch NaN.
    """
    if epoch_select_key(config) == "val_loss":
        return MaskAwareEarlyStopping(patience=config.EARLY, restore_best_weights=True, monitor="val_loss")
    return callbacks.EarlyStopping(patience=config.EARLY, restore_best_weights=True, **_selection(config))


@Callbacks.register(name="model_checkpoint", tags=["persistence", "default"])
def build_model_checkpoint(config, context):
    """Best weights by the selection metric (val_loss by default; ``Config.EPOCH_SELECT_METRIC``) to MODEL_PATH, among
    the epochs whose validation pass masked nothing (NT-481: :class:`MaskAwareModelCheckpoint` on val_loss)."""
    if epoch_select_key(config) == "val_loss":
        return MaskAwareModelCheckpoint(config.MODEL_PATH, save_best_only=True, save_weights_only=True,
                                        monitor="val_loss")
    return callbacks.ModelCheckpoint(config.MODEL_PATH, save_best_only=True, save_weights_only=True,
                                     **_selection(config))


@Callbacks.register(name="mcc_early_stopping", tags=["regularization", "direction"])
def build_mcc_early_stopping(config, context):
    """EarlyStopping on the primary horizon's val_dir_mcc (h1 at three horizons, NT-042; max); opt-in,
    without weight restore."""
    from neural_trade.core.horizons import n_horizons, primary_key

    return callbacks.EarlyStopping(monitor=f"val_dir_mcc_{primary_key(n_horizons(config))}", mode="max",
                                   patience=config.EARLY,
                                   restore_best_weights=False)


class ReduceLRBothOptimizers(callbacks.ReduceLROnPlateau):
    """``ReduceLROnPlateau``, but the same factor also scales ``model.indicator_optimizer``.

    Keras's ``ReduceLROnPlateau`` only ever reads and writes ``model.optimizer`` (Keras 2.10
    source): the indicator logits' own optimizer (``CustomTrainModel.indicator_optimizer``) is
    never touched. NT-097 / ``B_model_indicators.md`` 2.2 and 7.10: in six real runs the indicator
    LR stayed at ``LR * INDICATOR_LR_MULT`` (0.005) for the whole run while the main LR fell to
    0.000125-0.0005, so the ratio between them grew from 5 to 10-40 late in training and the
    periods drifted instead of settling. ``Config.LR_SCHEDULE_BOTH_OPTIMIZERS`` selects this class
    instead of the plain one; off (default) reproduces today's behaviour exactly.
    """

    def on_epoch_end(self, epoch, logs=None):
        opt = getattr(self.model, "optimizer", None)
        before = float(tf.keras.backend.get_value(opt.lr)) if opt is not None else None
        super().on_epoch_end(epoch, logs)
        ind_opt = getattr(self.model, "indicator_optimizer", None)
        if opt is None or ind_opt is None or not before or before <= 0:
            return
        after = float(tf.keras.backend.get_value(opt.lr))
        if after != before:
            ind_lr = float(tf.keras.backend.get_value(ind_opt.lr))
            tf.keras.backend.set_value(ind_opt.lr, ind_lr * (after / before))


@Callbacks.register(name="reduce_lr_on_plateau", tags=["schedule", "default"])
def build_reduce_lr_on_plateau(config, context):
    """Halve the learning rate after PATIENCE epochs without val_loss improvement.

    ``Config.LR_SCHEDULE_BOTH_OPTIMIZERS`` (default False, today's behaviour): scales only the
    main optimizer. True (NT-097 point 10) also scales the indicator optimizer by the same factor
    every time the plateau callback would touch the main one (:class:`ReduceLRBothOptimizers`).
    """
    cls = (ReduceLRBothOptimizers if getattr(config, "LR_SCHEDULE_BOTH_OPTIMIZERS", False)
          else callbacks.ReduceLROnPlateau)
    return cls(monitor="val_loss", factor=0.5, patience=config.PATIENCE)


@Callbacks.register(name="tqdm_progress", tags=["progress", "console", "default"])
def build_tqdm_progress(config, context):
    """Console progress bars."""
    return TqdmCallback()


@Callbacks.register(name="params_logger", tags=["logging", "indicators", "default"])
def build_params_logger(config, context):
    """Learned indicator periods per epoch to indicator_params_history.csv inside the run directory.

    Skipped without one (NT-028, D-029): same reasoning as ``csv_logger``.
    """
    if context.run_dir is None:
        return []
    return ParamsLogger(layer=context.indicator_layer, out_csv=context.path("indicator_params_history.csv"))


@Callbacks.register(name="jsonl_epoch_logger", tags=["logging", "telemetry"])
def build_jsonl_epoch_logger(config, context):
    """Append-only metrics.jsonl + status.json (never raises)."""
    from neural_trade.telemetry.epoch_callback import JsonlEpochLogger

    return JsonlEpochLogger(context.run_dir or ".", context.indicator_layer, context.run_id)


@Callbacks.register(name="lambda_schedule", tags=["schedule", "loss_weights"])
def build_lambda_schedule(config, context):
    """Config.LOSS_WEIGHT_SCHEDULE applied at each epoch start."""
    return LambdaScheduleCallback(getattr(config, "LOSS_WEIGHT_SCHEDULE", None) or {})


@Callbacks.register(name="metric_threshold", tags=["safety"])
def build_metric_threshold(config, context):
    """Stop on a non-finite or out-of-range metric (settings in context.extra["metric_threshold"])."""
    return MetricThresholdStop(**dict(context.extra.get("metric_threshold", {})))


@Callbacks.register(name="tensorboard", tags=["logging", "visualization"], dependencies=["tensorboard"])
def build_tensorboard(config, context):
    """TensorBoard scalars under <run>/tb."""
    return callbacks.TensorBoard(log_dir=context.path("tb"), write_graph=False, profile_batch=0)


@Callbacks.register(name="interactive_plot", tags=["visualization", "notebook"],
                    dependencies=["ipywidgets", "IPython", "plotly"])
def build_interactive_plot(config, context):
    """The notebook's live Plotly dashboard (widgets passed in context.extra["interactive_plot"])."""
    from neural_trade.visualization.plotly_training import make_interactive_plot_callback

    return make_interactive_plot_callback(config=config, **dict(context.extra.get("interactive_plot", {})))


@Callbacks.register(name="training_monitor", tags=["safety", "telemetry"])
def build_training_monitor(config, context):
    """NT-327: the detectors-during-training monitor, without an output probe (the trainer adds its own with
    a validation batch; this entry is for a ``Config.CALLBACKS`` list or a custom loop). ``Config.MONITOR_MODE``
    (NT-334) applies here too: ``soft`` builds a monitor whose alarms never stop the run; ``off`` builds nothing
    (an empty list, which ``build_callbacks`` skips; a bare ``None`` would be refused as not a Callback). So does
    ``Config.MONITOR_THRESHOLDS`` (NT-333): the monitor reads the file it names."""
    from neural_trade.training.monitor import TrainingMonitor, monitor_mode_of, monitor_thresholds_of

    mode = monitor_mode_of(config)
    if mode == "off":
        return []
    return TrainingMonitor(context.run_dir, run_id=context.run_id, mode=mode,
                           thresholds_path=monitor_thresholds_of(config))
