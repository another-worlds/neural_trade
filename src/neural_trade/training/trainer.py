"""train_and_evaluate: the end-to-end training entry point (moved from model.py in B10).

data (DataProcessor) -> model (Models registry) -> objective (Losses registry) -> optimizers
(Optimizers registry) -> optional loss-weight calibration -> ablations -> fit with early
stopping on the VALIDATION block -> the best-validation weights put back (see
:func:`_serve_best_weights`) -> predictions on test -> CalibrationPipeline fit on the
CALIBRATION block and applied to test -> TrainResult.

The served epoch (1-based, the weights that are evaluated, calibrated and bundled) is recorded on
the TrainResult (``weights_epoch``, ``weights_val_loss``, and the metric that chose it with its value
there: ``weights_select_metric``, ``weights_select_value``; ``Config.EPOCH_SELECT_METRIC``, NT-103), in
``artifacts/meta.json`` and in the run's ``status.json``. Every epoch's logs carry the learning rates
it trained with (``lr_used``, ``lr_indicator_used``; :class:`LearningRateInEffect`), whatever the
callback order.
"""
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

from neural_trade.core.config import Config, epoch_select_key
from neural_trade.core.horizons import keys_for, keys_of
from neural_trade.data.datasets import create_datasets
from neural_trade.data.processor import DataProcessor
from neural_trade.utils.seeding import seed_everything, set_arithmetic_rewrite
from neural_trade.metrics.evaluate import _compute_all_horizon_metrics
from neural_trade.registries.models import Models
from neural_trade.models.layers.direction_skip import fit_direction_skip
from neural_trade.models.layers.trunk_input_norm import fit_trunk_input_norm
from neural_trade.core.postprocess import heads_to_predictions
from neural_trade.registries.callbacks import build_callbacks
from neural_trade.training.callbacks import (ProperScores, ProperScoresUnusable, TrainContext,
                                             masked_validation_epochs)
from neural_trade.training.custom_model import CustomTrainModel
from neural_trade.training.lambda_calibration import calibrate_loss_weights
from neural_trade.training.lambdas import ablate
from neural_trade.training.monitor import HardAlarmError, TrainingMonitor, build_monitor, monitor_thresholds_of
from neural_trade.training.optim import build_optimizers
from neural_trade.training import preflight
from neural_trade.training.unsigned import fit_unsigned_head, split_model_outputs, unsigned_outputs

try:
    from neural_trade.calibration import CalibrationPipeline as _CalibrationPipeline
except Exception:  # pragma: no cover
    _CalibrationPipeline = None

logger = logging.getLogger(__name__)


@dataclass
class TrainResult:
    """Single-source-of-truth training + inference output bundle."""

    config: 'Config'
    model: 'CustomTrainModel'
    target_scaler: StandardScaler
    input_scaler: Optional[StandardScaler]

    X_test_seq: np.ndarray
    y_test: np.ndarray  # raw deltas [N,3]
    last_close_test: np.ndarray
    extended_trends_test: np.ndarray
    history: Any

    # Predictions are raw (inverse-scaled) deltas and head outputs.
    predictions: Dict[str, Dict[str, np.ndarray]]
    metrics: Dict[str, Any]
    calibration_pipeline: Optional[Any] = None  # CalibrationPipeline, None if not fitted
    calibration_lambdas: Optional[Dict[str, float]] = None  # Lambdas after pre-training calibration
    # Calibration-split artefacts (None when fit_calibration=False or the pipeline failed).
    predictions_cal: Optional[Dict[str, Dict[str, np.ndarray]]] = None
    predictions_calibrated: Optional[Dict[str, Any]] = None  # CalibrationPipeline.apply(predictions) on TEST
    calibration_report: Optional[Dict[str, Dict[str, float]]] = None  # conformal coverage on TEST, per horizon
    y_cal: Optional[np.ndarray] = None
    last_close_cal: Optional[np.ndarray] = None
    fold: Optional[Any] = None  # FoldIndices used for the split
    normalizer: Optional[Any] = None  # data.scaling.WindowNormalizer fitted on train
    windows_test: Optional[np.ndarray] = None  # RAW test windows [N, LOOKBACK]
    windows_cal: Optional[np.ndarray] = None   # RAW calibration windows
    artifacts_dir: Optional[str] = None  # where the serving bundle was written, if any
    # The epoch (1-based) whose weights the model holds after training: the weights that are
    # evaluated on TEST, calibrated and bundled. None when no training ran (weights loaded).
    weights_epoch: Optional[int] = None
    weights_val_loss: Optional[float] = None   # validation loss of that epoch
    weights_source: Optional[str] = None       # how that epoch was chosen (for the logs and the dashboard)
    # The metric that chose it (Config.EPOCH_SELECT_METRIC, NT-103: 'val_loss' or 'proper_scores') and its value at
    # that epoch (val_loss, or val_proper_scores). None when no training ran.
    weights_select_metric: Optional[str] = None
    weights_select_value: Optional[float] = None
    # NT-481: the 1-based epochs whose validation pass masked a value (training.callbacks.masked_validation; never
    # selected while another epoch is eligible), and whether the served epoch is one of them. None when no training ran.
    val_masked_epochs: Optional[List[int]] = None
    weights_epoch_masked: Optional[bool] = None
    # NT-320 (Config.UNSIGNED_TARGETS): the unsigned head's record (training.unsigned.unsigned_outputs: the events,
    # the fitted baseline, and per block "test" / "cal" the head's and the baseline's probabilities and the labels);
    # None without the head
    unsigned: Optional[Dict[str, Any]] = None
    # NT-438: the HAR context (calibration.har.har_context) of the calibration (with the fit targets) and test
    # decision bars, when VARIANCE_CALIBRATION or CONFORMAL_SCALE is 'har'; None otherwise
    har_context_cal: Optional[Dict[str, np.ndarray]] = None
    har_context_test: Optional[Dict[str, np.ndarray]] = None


def _report_device() -> None:
    """Say which device trains; warn loudly when a GPU is absent without having been disabled on purpose."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        logger.info("Training on %s", ", ".join(g.name for g in gpus))
    elif os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() != "-1":
        logger.warning("No GPU is visible to TensorFlow: training runs on the CPU, several times slower. "
                       "On Windows, import neural_trade before tensorflow (it puts the conda env's CUDA DLLs "
                       "on PATH) or start Python from an activated conda environment.")


def _har_contexts(cfg: 'Config', data_processor, df, last_close_test) -> tuple:
    """NT-438: ``(context of the calibration block, context of the test block)`` for a served HAR
    (``calibration.har.har_context`` at each block's decision bars, the calibration one with the fit targets), or
    ``(None, None)`` when neither VARIANCE_CALIBRATION nor CONFORMAL_SCALE is 'har'.

    Called after the split and before any training step, so a history or a calibration block the HAR cannot be
    served on is refused by name before the GPU time is spent (``calibration.har.HarError``). The decision bars are
    the blocks' ``anchor - 1`` (the bars of their last closes, checked here), the same bars
    ``data.processor.split_arrays`` gives the report's ``har`` baseline."""
    from neural_trade.calibration.har import (HarError, har_context, har_settings, require_fit_block,
                                              require_full_history)

    settings = har_settings(cfg)
    if not settings:
        return None, None
    setting = " and ".join(settings)
    plan, fold = getattr(data_processor, "_plan", None), getattr(data_processor, "fold", None)
    if plan is None or fold is None:
        raise HarError(f"{setting}: the HAR reads the decision bars of the blocks, which only a DataProcessor that "
                       f"built its windows from the bar frame knows (prepare_datasets(df, close))")
    anchors = np.asarray(plan.anchors)[int(getattr(data_processor, "_lo", 0) or 0):]
    cal_bars, test_bars = anchors[fold.cal] - 1, anchors[fold.test] - 1
    close = df["Close"].to_numpy(dtype="float32")
    cb = data_processor.cal_block
    if not (np.array_equal(close[cal_bars], np.asarray(cb["last_close"]).reshape(-1))
            and np.array_equal(close[test_bars], np.asarray(last_close_test).reshape(-1))):
        raise RuntimeError("NT-438: the blocks' decision bars do not hold their last closes (a windowing bug)")
    steps = tuple(int(s) for s in cfg.HORIZON_STEPS)
    ctx_cal = har_context(df, cal_bars, horizon_steps=steps)
    ctx_test = har_context(df, test_bars)
    require_full_history(ctx_cal["decision_bar"], what="the calibration block", setting=setting)
    require_full_history(ctx_test["decision_bar"], what="the test block", setting=setting)
    require_fit_block(ctx_cal, what="the calibration block", setting=setting)
    return ctx_cal, ctx_test


def _apply_config_overrides(config: 'Config', overrides: Optional[dict]) -> 'Config':
    """Validated update: unknown names raise InvalidConfigurationError with suggestions
    (the old setattr loop silently created misspelled attributes that nothing read)."""
    if not overrides:
        return config
    return config.override(**dict(overrides))


def _temperature_of(pipeline, h):
    """Fitted temperature for horizon *h* from a CalibrationPipeline, NaN if unavailable."""
    ts = getattr(pipeline, 'temperature_scaler', None)
    for attr in ('temperatures', 'temperature', 'T', 'temps', '_temperatures'):
        v = getattr(ts, attr, None)
        if isinstance(v, dict) and h in v:
            try:
                return float(v[h])
            except (TypeError, ValueError):
                return float('nan')
    return float('nan')


def _calibration_coverage_report(calibrated, y_true_raw, pipeline, alpha=0.1):
    """Empirical coverage / mean width of the conformal intervals on a held-out split, per horizon."""
    report = {}
    y = np.asarray(y_true_raw, dtype=float)
    for i, h in enumerate(keys_of(calibrated.get("intervals"))):
        if y.ndim < 2 or i >= y.shape[1] or h not in calibrated.get("intervals", {}):
            continue
        lo, hi = calibrated["intervals"][h]
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        m = min(len(lo), y.shape[0])
        inside = (y[:m, i] >= lo[:m]) & (y[:m, i] <= hi[:m])
        report[h] = {
            "coverage90": float(np.mean(inside)) if m else float('nan'),
            "width90": float(np.mean(hi[:m] - lo[:m])) if m else float('nan'),
            "temperature": _temperature_of(pipeline, h),
            "target": 1.0 - alpha,
            "n": int(m),
        }
    return report


def _predict_heads(model, X, n, target_scaler, cfg, batch_size=None):
    """Run the model on scaled windows and return the raw-unit predictions dict.

    {"delta": {h: raw $ deltas}, "direction_prob": {h: P(up) in [0, 1]}, "variance": {h: scaled var}}
    Shared with serving (neural_trade.core.postprocess), so served and reported predictions match.
    """
    bs = int(batch_size or getattr(cfg, 'BATCH_SIZE', 64))
    ds = tf.data.Dataset.from_tensor_slices(np.asarray(X, dtype='float32')).batch(bs)
    heads = model.predict(ds, verbose=0)
    heads, _ = split_model_outputs(model, heads)   # NT-320: the unsigned head's logits are not a predictive head
    return heads_to_predictions(heads, n, float(target_scaler.scale_[0]), float(target_scaler.mean_[0]), cfg)


def _finite_or_none(v) -> Optional[float]:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _serve_best_weights(model, callbacks_list, history, *,
                        monitor: str = "val_loss") -> Tuple[Optional[int], Optional[float], str]:
    """Put the best weights by ``monitor`` back into ``model`` and say which epoch is served.

    Keras 2.10 ``EarlyStopping(restore_best_weights=True)`` restores the best weights only when it
    stops training itself (``set_weights`` sits inside its ``wait >= patience`` branch; its
    ``on_train_end`` only prints). A run that reaches the epoch cap, or that the notebook's Stop
    button ends, kept the LAST epoch's weights, so TEST, calibration and the bundle silently used a
    model other than the best-validation one. This restores the stopper's ``best_weights`` whenever
    it did not stop the run (``stopped_epoch == 0``), which is the Keras 3 behaviour.

    ``monitor`` is the epoch-log key the run selects on (``Config.EPOCH_SELECT_METRIC``, NT-103): the
    restoring stopper that watches it is the one served. Returns ``(epoch, val_loss, source)``: the
    1-based epoch whose weights ``model`` now holds, its validation loss, and a short description of
    how it was chosen. Without a restoring stopper on ``monitor`` the last epoch is served.
    """
    hist = getattr(history, "history", None) or {}
    val = list(hist.get("val_loss", []) or [])
    sel = val if monitor == "val_loss" else list(hist.get(monitor, []) or [])
    what = "best validation epoch" if monitor == "val_loss" else f"best epoch by {monitor}"
    es = next((c for c in callbacks_list or []
               if isinstance(c, tf.keras.callbacks.EarlyStopping) and getattr(c, "restore_best_weights", False)
               and getattr(c, "monitor", None) == monitor), None)
    if es is not None and getattr(es, "best_weights", None) is not None:
        best_epoch = getattr(es, "best_epoch", None)
        if best_epoch is None:  # older Keras: the stopper does not record it
            finite = [(v, i) for i, v in enumerate(sel) if _finite_or_none(v) is not None]
            best_epoch = min(finite)[1] if finite else 0
        epoch = int(best_epoch) + 1
        if not getattr(es, "stopped_epoch", 0):
            model.set_weights(es.best_weights)
            source = (f"{what}, restored after training "
                      f"(EarlyStopping did not stop the run: {len(val)} epochs ran)")
        else:
            source = f"{what}, restored by EarlyStopping (stopped at epoch {int(es.stopped_epoch) + 1})"
        if getattr(es, "fallback", False):   # NT-481: training.callbacks.MaskAwareEarlyStopping found no eligible epoch
            source += ("; no epoch's validation pass was free of masked values, so the lowest val_loss is served, "
                       "a masked epoch (NT-481)")
        # the stopper's best is val_loss itself only when it watches val_loss
        vl = _finite_or_none(getattr(es, "best", None)) if monitor == "val_loss" else None
        if vl is None and 0 < epoch <= len(val):
            vl = _finite_or_none(val[epoch - 1])
        return epoch, vl, source
    if val:
        return len(val), _finite_or_none(val[-1]), f"last epoch (no EarlyStopping restoring the best {monitor})"
    return None, None, "unknown (no validation history)"


def _logged_at(history, key: str, epoch: Optional[int]) -> Optional[float]:
    """The finite value of ``key`` that epoch ``epoch`` (1-based) logged, else None."""
    values = list((getattr(history, "history", None) or {}).get(key, []) or [])
    return _finite_or_none(values[epoch - 1]) if epoch is not None and 0 < epoch <= len(values) else None


def _selected_value(select_key: str, history, epoch: Optional[int], val_loss: Optional[float]) -> Optional[float]:
    """The value of the selection metric at the served epoch (NT-103's ``weights_select_value``): its validation loss
    under ``val_loss``, else what the epoch logged under ``select_key`` (``val_proper_scores``)."""
    return val_loss if select_key == "val_loss" else _logged_at(history, select_key, epoch)


def _record_failure_in_status(run_context, exc: BaseException) -> None:
    """Record in the run's status.json that training failed and why (NT-481: ``failed`` true, ``done`` false, and
    ``error`` with the exception's type and message; telemetry: never raises). The engine also writes it to its
    result.json; a notebook or CLI run directory has only this."""
    run_dir = getattr(run_context, "run_dir", None)
    if run_dir is None:
        return
    path = Path(run_dir) / "status.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        status.update(done=False, failed=True, error={"type": type(exc).__name__, "message": str(exc)})
        path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    except Exception:
        logger.warning("could not record the failure in %s", path, exc_info=True)


def _record_monitor_mode_in_status(run_context, mode: str) -> None:
    """Add ``monitor_mode`` (NT-334: how the training monitor watched this run, 'on', 'soft' or 'off') to the run's
    status.json (telemetry: never raises). Called after ``fit`` and when a hard alarm stops it, because the per-epoch
    logger rewrites status.json wholesale."""
    run_dir = getattr(run_context, "run_dir", None)
    if run_dir is None:
        return
    path = Path(run_dir) / "status.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        status["monitor_mode"] = mode
        path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    except Exception:
        logger.warning("could not record the monitor mode in %s", path, exc_info=True)


def _record_served_epoch_in_status(run_context, epoch, val_loss, source, select_metric=None,
                                   select_value=None, *, masked_epochs=None, epoch_masked=None) -> None:
    """Add the served epoch, and the metric that chose it with its value there (NT-103), to the run's status.json
    (telemetry: never raises). NT-481: also the 1-based epochs whose validation pass masked a value
    (``val_masked_epochs``) and whether the served epoch is one of them (``weights_epoch_masked``)."""
    run_dir = getattr(run_context, "run_dir", None)
    if run_dir is None:
        return
    path = Path(run_dir) / "status.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        status.update(weights_epoch=epoch, weights_val_loss=val_loss, weights_source=source,
                      weights_select_metric=select_metric, weights_select_value=select_value,
                      val_masked_epochs=masked_epochs, weights_epoch_masked=epoch_masked)
        path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    except Exception:
        logger.warning("could not record the served epoch in %s", path, exc_info=True)


def _record_calib_failure_in_status(run_context, calib_lambdas) -> None:
    """Merge the loss-weight calibration's failure (NT-111: ``calib_failed`` true, ``calib_mode``,
    ``calib_error``) into the run's status.json (telemetry: never raises). Called twice: right
    after ``calibrate_loss_weights`` returns (covers a warm-started run that never calls ``fit``,
    so JsonlEpochLogger never writes status.json at all) and again after ``fit`` completes (every
    epoch's own status.json write replaces the file wholesale, see JsonlEpochLogger._write_status,
    so the first call's flag would otherwise be overwritten the moment training produced any epoch).
    """
    if not calib_lambdas or not calib_lambdas.get('calib_failed'):
        return
    run_dir = getattr(run_context, "run_dir", None)
    if run_dir is None:
        return
    path = Path(run_dir) / "status.json"
    try:
        status = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        status.update(calib_failed=True, calib_mode=calib_lambdas.get('calib_mode'),
                     calib_error=calib_lambdas.get('calib_error'))
        path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    except Exception:
        logger.warning("could not record the calibration failure in %s", path, exc_info=True)


def _with_epoch_logger(names: List[str]) -> List[str]:
    """``names`` plus 'jsonl_epoch_logger', placed before 'reduce_lr_on_plateau'.

    Callbacks run in list order at each epoch end. Appended last, the logger read the optimizer's
    learning rate AFTER ReduceLROnPlateau had cut it, so the 'lr' it recorded for epoch e was the
    rate of epoch e + 1. Before the scheduler it records the rate the epoch was trained with.
    """
    out = list(names)
    if "jsonl_epoch_logger" not in out:
        at = out.index("reduce_lr_on_plateau") if "reduce_lr_on_plateau" in out else len(out)
        out.insert(at, "jsonl_epoch_logger")
    return out


class LearningRateInEffect(tf.keras.callbacks.Callback):
    """Adds the learning rates each epoch trained with to that epoch's logs: ``lr_used`` (network
    optimizer) and ``lr_indicator_used`` (indicator-period optimizer).

    They are read when the epoch STARTS, so they do not depend on where a logger sits relative to
    ReduceLROnPlateau, which cuts the rate at the epoch's end (a logger after it records the next
    epoch's rate as 'lr'). ``train_and_evaluate`` puts this callback first; Keras passes one logs dict
    to every callback in turn, so the jsonl logger, the CSV logger, History and the notebook all get
    the keys. Never raises.
    """

    def __init__(self):
        super().__init__()
        self._rates: Dict[str, float] = {}

    def on_epoch_begin(self, epoch, logs=None):
        self._rates = {}
        for key, attr in (("lr_used", "optimizer"), ("lr_indicator_used", "indicator_optimizer")):
            opt = getattr(self.model, attr, None)
            try:
                if opt is not None:
                    self._rates[key] = float(tf.keras.backend.get_value(opt.learning_rate))
            except Exception:  # a schedule object, or no optimizer yet: telemetry only
                logger.debug("learning rate of %s not readable", attr, exc_info=True)

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs.update(self._rates)


def train_and_evaluate(
    *,
    config: Optional['Config'] = None,
    config_overrides: Optional[dict] = None,
    csv_path: Optional[str] = None,
    read_csv_kwargs: Optional[dict] = None,
    epochs: Optional[int] = None,
    force: bool = False,
    calibrate: bool = True,
    fit_calibration: bool = True,
    extra_callbacks: Optional[List[tf.keras.callbacks.Callback]] = None,
    run_context=None,
    save_artifacts: Optional[bool] = None,
    loss_weights_only: bool = False,
) -> TrainResult:
    """Train (optionally) and evaluate, returning a rich result bundle.

    This is intended to be the notebook's single source of truth for:
    - data prep + scaling
    - model heads and extraction
    - metrics and evaluation semantics

    ``loss_weights_only`` (NT-063 (1)): stop right after the loss-weight calibration pass and return its result (the
    dict of ``calibrate_loss_weights``, or None when it failed) instead of a TrainResult: nothing is trained, written
    or bundled. The experiment engine's ``lambda_calibration: once`` measures a scenario's weights this way, on the
    same data, model and datasets as a cell's training.
    """

    cfg = config or Config()
    if csv_path is not None:
        cfg.CSV_PATH = csv_path
    cfg = _apply_config_overrides(cfg, config_overrides)
    cfg.validate()  # P0-3 / P1-4: early enforcement (added in Config refactor)
    requested = preflight.requested_of(cfg)  # NT-325: the configuration as requested, compared before the first step
    # Seed AFTER the overrides: seeding first ignored a SEED given in config_overrides.
    seed_everything(int(getattr(cfg, 'SEED', 42)))
    set_arithmetic_rewrite(cfg)   # explicit per run (NT-047; utils.seeding)
    _report_device()

    logger.info("Starting enhanced model training with extended trend features...")
    data_processor = DataProcessor(cfg)
    df, close_values = data_processor.load_and_prepare_data(read_csv_kwargs=read_csv_kwargs)

    (X_train_seq, y_train_scaled, last_close_train, extended_trends_train,
     X_test_seq, y_test_scaled, last_close_test, extended_trends_test,
     y_train, y_test, target_scaler) = data_processor.prepare_datasets(df, close_values)

    # NT-438 / NT-319 (1): a served HAR (VARIANCE_CALIBRATION or CONFORMAL_SCALE 'har') reads the bars before each
    # decision bar; its contexts are built and checked here, before any training step, so a short history or
    # calibration block is refused by name before the training time is spent (no silent fallback).
    har_ctx_cal = har_ctx_test = None
    _variance_mode = str(getattr(cfg, 'VARIANCE_CALIBRATION', 'none'))
    if fit_calibration and _CalibrationPipeline is not None:
        har_ctx_cal, har_ctx_test = _har_contexts(cfg, data_processor, df, last_close_test)
    elif _variance_mode != 'none' or str(getattr(cfg, 'CONFORMAL_SCALE', 'none')) == 'har':
        logger.warning("VARIANCE_CALIBRATION=%r / CONFORMAL_SCALE=%r: no calibration pipeline is fitted "
                       "(fit_calibration=False), so this run serves the variance head and no intervals",
                       _variance_mode, getattr(cfg, 'CONFORMAL_SCALE', 'none'))

    input_scaler = getattr(data_processor, 'input_scaler', None)
    base_model = Models.build(getattr(cfg, 'MODEL_NAME', None), cfg)
    # TRUNK_INPUT_NORM (NT-305): measure and freeze the trunk-input statistics on the TRAINING windows
    # only, at the initial weights, before calibration or any training step. Off: nothing runs.
    if str(getattr(cfg, 'TRUNK_INPUT_NORM', 'none')).lower() != 'none':
        fit_trunk_input_norm(base_model, X_train_seq)
    # DIRECTION_SKIP_STANDARDIZE / DIRECTION_SKIP_INIT='logistic' (NT-307): the skip features'
    # statistics and the fitted logistic start, from the TRAINING windows and their labels only.
    # Off (the defaults): nothing runs.
    fit_direction_skip(base_model, cfg, X_train_seq, y_train, last_close_train)
    # UNSIGNED_TARGETS (NT-320): the unsigned head's skip set to the HAR logistic fitted on the TRAINING windows and
    # their labels only. Off (the default): nothing runs, and no labels exist.
    unsigned_labels = getattr(data_processor, 'unsigned_labels', None) or {}
    unsigned_baseline = fit_unsigned_head(base_model, cfg, X_train_seq, unsigned_labels.get('train'))
    optimizer_pair = build_optimizers(cfg)  # Optimizers registry: OPTIMIZER_NAME, INDICATOR_OPTIMIZER_NAME
    pred_scale = np.std(y_train) if np.std(y_train) > 0 else 1.0
    pred_mean = np.mean(y_train)
    custom_model = CustomTrainModel(
        base_model=base_model,
        pred_scale=pred_scale,
        pred_mean=pred_mean,
        lambda_point=cfg.LAMBDA_POINT,
        lambda_local_trend=cfg.LAMBDA_LOCAL_TREND,
        lambda_global_trend=cfg.LAMBDA_GLOBAL_TREND,
        lambda_extended_trend=cfg.LAMBDA_EXTENDED_TREND,
        lambda_dir=cfg.LAMBDA_DIR,
        config=cfg,
        indicator_optimizer=optimizer_pair.indicator,
        inputs=base_model.inputs,
        outputs=base_model.outputs,
    )

    _vb = data_processor.val_block  # early stopping / checkpoint / LR select on the VALIDATION block, never on test
    train_ds, val_ds = create_datasets(cfg,
        X_train_seq, y_train_scaled, last_close_train, extended_trends_train,
        _vb["X"], _vb["y_scaled"], _vb["last_close"], _vb["extended_trends"],
        # NT-320: with the unsigned head every batch carries its labels as a fifth element
        **({"unsigned_train": unsigned_labels["train"], "unsigned_test": unsigned_labels["val"]}
           if unsigned_labels else {}),
    )

    # Pre-training loss-weight calibration (training.lambda_calibration); restores on failure.
    _calib_lambdas: Optional[Dict[str, float]] = None
    if calibrate is True:
        _calib_lambdas = calibrate_loss_weights(custom_model, train_ds, cfg, X_train_seq.shape[0])
        if run_context is not None:
            # First write: covers a warm-started run (below) that never calls fit(), so no other
            # status.json write would ever happen.
            _record_calib_failure_in_status(run_context, _calib_lambdas)
    if loss_weights_only:       # NT-063 (1): the measurement only (experiments.runner.measure_loss_weights)
        return _calib_lambdas
    # Ablations (Config.ABLATE_LAMBDAS) apply AFTER calibration so toggling one term never
    # rescales the others through the calibration reference.
    if getattr(cfg, 'ABLATE_LAMBDAS', None):
        ablate(custom_model, cfg.ABLATE_LAMBDAS)

    custom_model.compile(optimizer=optimizer_pair.main)

    learnable_layer = None
    for layer in custom_model.layers:
        if getattr(layer, 'name', '').startswith('learnable_indicators'):
            learnable_layer = layer
            break
    # Callbacks registry, Config.CALLBACKS in order (the default is the previously hard-coded list).
    # S21: exactly one EarlyStopping (val_loss, restore best); the MCC stopper is opt-in only.
    context = TrainContext(model=custom_model, indicator_layer=learnable_layer,
                           run_dir=getattr(run_context, 'run_dir', None), run_id=getattr(run_context, 'run_id', None))
    names = list(getattr(cfg, 'CALLBACKS', []) or [])
    if run_context is not None:
        names = _with_epoch_logger(names)
    if getattr(cfg, 'LOSS_WEIGHT_SCHEDULE', None) and 'lambda_schedule' not in names:
        names.append('lambda_schedule')
    # First: the learning rates of each epoch, read before any callback can change them (LearningRateInEffect).
    # NT-103: with EPOCH_SELECT_METRIC 'proper_scores', ProperScores comes next, so every callback after it (the
    # stopper and the checkpoint that monitor its value, the loggers, History) reads val_proper_scores, whatever
    # Config.CALLBACKS lists and in whatever order. With 'val_loss' the list is exactly what it was.
    select_key = epoch_select_key(cfg)
    callbacks_list = ([LearningRateInEffect()] + ([ProperScores()] if select_key != "val_loss" else [])
                      + build_callbacks(cfg, context, names))
    # NT-327 (D-074): the detectors watch the signals the run logs and raise alarms (alarms.jsonl in a run
    # directory); a hard alarm stops the run. Thresholds and cadence live in the frozen file that
    # Config.MONITOR_THRESHOLDS names (NT-333), and monitor.json records which file it was and its sha256;
    # Config.MONITOR_MODE (NT-334) picks 'on', 'soft' (no alarm stops the run) or 'off' (build_monitor returns None:
    # no callback at all). Last of the built-in callbacks, so it reads the epoch logs after every other callback
    # has added to them.
    monitor = build_monitor(cfg, run_dir=getattr(run_context, 'run_dir', None), val_x=_vb["X"],
                            val_y=_vb["y_scaled"], run_id=getattr(run_context, 'run_id', None),
                            thresholds_path=monitor_thresholds_of(cfg))
    if monitor is not None and not any(isinstance(c, TrainingMonitor) for c in callbacks_list):
        callbacks_list.append(monitor)
    if extra_callbacks:
        callbacks_list += list(extra_callbacks)
    # how this run is actually watched (status.json 'monitor_mode'): the mode of the monitor in the callbacks, else off
    monitor_mode = next((getattr(c, "mode", "on") for c in callbacks_list if isinstance(c, TrainingMonitor)), "off")

    # NT-325 (D-074): the preflight, before the first training step: the effective configuration against the
    # requested one, and the knob census (preflight.json in a run directory; PREFLIGHT: block raises).
    pf_record = preflight.gate(cfg, requested, custom_model, optimizer_pair, run_context=run_context,
                               callbacks=callbacks_list, calib_lambdas=_calib_lambdas, calibrated=calibrate is True,
                               trains=not (os.path.exists(cfg.MODEL_PATH) and not force))

    actual_epochs = int(epochs) if epochs is not None else int(cfg.EPOCHS)
    # The validation size, for live dashboards (a callback sees only the model): the chance band
    # of a validation metric depends on it.
    try:
        custom_model.n_val_samples = int(np.asarray(_vb["y_scaled"]).shape[0])
    except Exception:
        logger.debug("validation size not attached to the model", exc_info=True)
    history = None
    weights_epoch: Optional[int] = None
    weights_val_loss: Optional[float] = None
    weights_source: Optional[str] = None
    weights_select_metric: Optional[str] = None
    weights_select_value: Optional[float] = None
    val_masked_epochs: Optional[List[int]] = None
    weights_epoch_masked: Optional[bool] = None
    if os.path.exists(cfg.MODEL_PATH) and not force:
        logger.info(f"Loading existing model weights from {cfg.MODEL_PATH}...")
        try:
            custom_model.load_weights(cfg.MODEL_PATH)
        except Exception as e:
            logger.warning(f"Warning: failed to load existing weights but continuing: {e}")
    else:
        if os.path.exists(cfg.MODEL_PATH) and force:
            try:
                custom_model.load_weights(cfg.MODEL_PATH)  # force=True retrains, warm-started from these
                logger.info("Warm start from existing weights %s", cfg.MODEL_PATH)
            except Exception:
                logger.warning("existing weights %s not loaded; training from scratch", cfg.MODEL_PATH,
                               exc_info=True)
        logger.info(f"Training for {actual_epochs} epochs...")
        try:
            history = custom_model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=actual_epochs,
                callbacks=callbacks_list,
                verbose=0,
            )
        except HardAlarmError:
            _record_monitor_mode_in_status(run_context, monitor_mode)
            raise
        except ProperScoresUnusable as exc:   # NT-481: the run directory says that the run failed, and why
            _record_failure_in_status(run_context, exc)
            raise
        # Before anything is predicted, calibrated or saved: serve the best weights by the selection metric.
        weights_epoch, weights_val_loss, weights_source = _serve_best_weights(custom_model, callbacks_list, history,
                                                                              monitor=select_key)
        weights_select_metric = cfg.EPOCH_SELECT_METRIC
        weights_select_value = _selected_value(select_key, history, weights_epoch, weights_val_loss)
        val_masked_epochs = masked_validation_epochs(history)
        weights_epoch_masked = weights_epoch in val_masked_epochs if weights_epoch is not None else None
        n_run = len((getattr(history, "history", None) or {}).get("val_loss", []) or [])
        logger.info("Serving the weights of epoch %s of %d (val_loss %s): %s", weights_epoch, n_run,
                    f"{weights_val_loss:.4f}" if weights_val_loss is not None else "n/a", weights_source)
        if val_masked_epochs:   # NT-481: such an epoch is never selected while another one is eligible
            logger.warning("The validation pass of epoch(s) %s masked non-finite values (the val_masked_* counters): "
                           "not eligible to be served or checkpointed (NT-481)", val_masked_epochs)
        if weights_epoch_masked:
            logger.warning("The SERVED epoch %s is one whose validation pass masked non-finite values, so its "
                           "val_loss is not the loss of the model's own forecasts: %s", weights_epoch, weights_source)
        if select_key != "val_loss":
            logger.info("Epoch selected on %s (EPOCH_SELECT_METRIC %s): %s at the served epoch", select_key,
                        weights_select_metric,
                        f"{weights_select_value:.4f}" if weights_select_value is not None else "n/a")
        if any(isinstance(c, tf.keras.callbacks.ModelCheckpoint) for c in callbacks_list):
            logger.info("model_checkpoint wrote the %s weights to %s",
                        "best-on-validation" if select_key == "val_loss" else f"best {select_key}", cfg.MODEL_PATH)
        if run_context is not None:
            _record_served_epoch_in_status(run_context, weights_epoch, weights_val_loss, weights_source,
                                           weights_select_metric, weights_select_value,
                                           masked_epochs=val_masked_epochs, epoch_masked=weights_epoch_masked)
            # Second write: the per-epoch logger rewrites status.json wholesale on every epoch
            # (and once more on_train_end), which would otherwise erase the first write above.
            _record_calib_failure_in_status(run_context, _calib_lambdas)
            preflight.record_in_status(run_context, pf_record)
            _record_monitor_mode_in_status(run_context, monitor_mode)
        # NT-028: nothing loads SCALER_PATH; it is written only as part of a run directory's record
        # (RunContext.create points it there), never into a bare working directory.
        if getattr(run_context, 'run_dir', None) is not None:
            try:
                joblib.dump(target_scaler, cfg.SCALER_PATH)
                if input_scaler is not None:
                    joblib.dump(input_scaler, cfg.SCALER_PATH.replace('.joblib', '_input.joblib'))
            except Exception:
                logger.exception("could not save the scalers to %s", cfg.SCALER_PATH)

    logger.info("Evaluating enhanced model...")
    predictions = _predict_heads(custom_model, X_test_seq, y_test.shape[0], target_scaler, cfg)
    run_keys = keys_for(cfg)
    y_pred_raw_h = [predictions["delta"][h] for h in run_keys]

    # === DIAGNOSTIC: Check prediction quality ===
    # Print statistics to help diagnose issues
    # Diagnostic: construct horizon labels from config.HORIZON_STEPS and RESAMPLE_MINUTES
    def _format_tf_local(minutes: int) -> str:
        if minutes % 1440 == 0:
            days = minutes // 1440
            return f"{days}d" if days > 1 else "1d"
        if minutes % 60 == 0:
            hours = minutes // 60
            return f"{hours}h"
        return f"{minutes}min"

    resample = int(getattr(cfg, 'RESAMPLE_MINUTES', 1))
    horizon_steps = list(getattr(cfg, 'HORIZON_STEPS', [1, 5, 15]))
    horizon_labels = [f"{k}(" + _format_tf_local(int(k_step * resample)) + ")" for k, k_step in zip(run_keys, horizon_steps)]

    logger.info("\n[Diagnostic: Prediction Statistics]")
    for h_idx, (h_name, y_pred_raw) in enumerate(zip(horizon_labels, y_pred_raw_h)):
        y_true_raw = y_test[:, h_idx]
        pred_mean = np.mean(y_pred_raw)
        pred_std = np.std(y_pred_raw)
        true_mean = np.mean(y_true_raw)
        true_std = np.std(y_true_raw)
        pred_min = np.min(y_pred_raw)
        pred_max = np.max(y_pred_raw)
        true_min = np.min(y_true_raw)
        true_max = np.max(y_true_raw)
        logger.info(f"  {h_name}: pred_mean={pred_mean:.6f}, true_mean={true_mean:.6f} | pred_std={pred_std:.6f}, true_std={true_std:.6f}")
        logger.info(f"         pred_range=[{pred_min:.6f}, {pred_max:.6f}], true_range=[{true_min:.6f}, {true_max:.6f}]")


    metrics = _compute_all_horizon_metrics(
        config=cfg,
        y_true_deltas=np.asarray(y_test),
        y_pred_deltas=predictions["delta"],
        last_close=np.asarray(last_close_test),
        dir_probs=predictions["direction_prob"],
    )

    # Attach a back-compat attribute
    try:
        custom_model.predictions_dict = predictions
    except Exception:
        logger.debug("could not attach predictions_dict to the model", exc_info=True)

    # Post-hoc calibration: fit on the CAL block, apply to the TEST predictions.
    # Previously it was fit on the test split itself (voiding the conformal guarantee and
    # contaminating every reported test metric) and nothing ever consumed the fit.
    cal_pipeline = None
    predictions_cal = None
    predictions_calibrated = None
    calibration_report: Optional[Dict[str, Any]] = None
    _cb = getattr(data_processor, 'cal_block', None)
    if fit_calibration and _CalibrationPipeline is not None and _cb is not None:
        try:
            logger.info("\nFitting CalibrationPipeline on the calibration split...")
            predictions_cal = _predict_heads(custom_model, _cb['X'], _cb['y_raw'].shape[0], target_scaler, cfg)
            cal_pipeline = _CalibrationPipeline(conformal_scale=getattr(cfg, 'CONFORMAL_SCALE', 'none'),
                                                shrink_delta=bool(getattr(cfg, 'DELTA_SHRINKAGE', False)),
                                                variance_calibration=_variance_mode)
            cal_pipeline.fit_from_arrays(
                predictions_dict=predictions_cal,
                y_true_delta_raw=np.asarray(_cb['y_raw'], dtype=float),
                last_close=np.asarray(_cb['last_close'], dtype=float),
                deadband_bps=float(getattr(cfg, 'DIR_DEADBAND_BPS', 0.0)),
                windows=_cb.get('X_raw'),
                pred_scale=float(target_scaler.scale_[0]),
                horizon_steps=tuple(cfg.HORIZON_STEPS),
                har_context=har_ctx_cal,
            )
            predictions_calibrated = cal_pipeline.apply(predictions, alpha=0.1,
                                                        windows=getattr(data_processor, 'test_windows_raw', None),
                                                        har_context=har_ctx_test,
                                                        last_close=np.asarray(last_close_test, dtype=float))
            calibration_report = _calibration_coverage_report(predictions_calibrated, np.asarray(y_test), cal_pipeline)
            for _h, _row in calibration_report.items():
                logger.info(f"  [test] {_h}: conformal coverage@90 = {_row['coverage90']:.3f} (target >= 0.90), "
                      f"mean width = {_row['width90']:.2f} raw units, T = {_row['temperature']:.3f}")
        except Exception as _cal_err:
            if _variance_mode != 'none' or har_ctx_cal is not None:
                # NT-438: a run that asked for a served variance (or the HAR interval scale) never falls back to the
                # variance head silently
                raise
            import traceback
            logger.warning(f"CalibrationPipeline fit FAILED (continuing without calibration): {_cal_err}")
            traceback.print_exc()
            cal_pipeline = None
            predictions_calibrated = None

    # NT-320: the unsigned head's probabilities, the baseline's and the labels on the test and calibration blocks
    unsigned_record = unsigned_outputs(custom_model, cfg, unsigned_baseline, {
        "test": (X_test_seq, unsigned_labels.get('test')),
        "cal": ((_cb['X'], unsigned_labels.get('cal')) if _cb is not None else (None, None))})

    result = TrainResult(
        config=cfg,
        model=custom_model,
        target_scaler=target_scaler,
        input_scaler=input_scaler,
        X_test_seq=X_test_seq,
        y_test=np.asarray(y_test),
        last_close_test=np.asarray(last_close_test),
        extended_trends_test=np.asarray(extended_trends_test),
        history=history,
        predictions=predictions,
        metrics=metrics,
        calibration_pipeline=cal_pipeline,
        calibration_lambdas=_calib_lambdas,
        predictions_cal=predictions_cal,
        predictions_calibrated=predictions_calibrated,
        calibration_report=calibration_report,
        y_cal=(np.asarray(_cb['y_raw']) if _cb is not None else None),
        last_close_cal=(np.asarray(_cb['last_close']) if _cb is not None else None),
        fold=getattr(data_processor, 'fold', None),
        windows_test=getattr(data_processor, 'test_windows_raw', None),
        windows_cal=(_cb.get('X_raw') if _cb is not None else None),
        normalizer=getattr(data_processor, 'normalizer', None),
        weights_epoch=weights_epoch,
        weights_val_loss=weights_val_loss,
        weights_source=weights_source,
        weights_select_metric=weights_select_metric,
        weights_select_value=weights_select_value,
        val_masked_epochs=val_masked_epochs,
        weights_epoch_masked=weights_epoch_masked,
        unsigned=unsigned_record,
        har_context_cal=har_ctx_cal,
        har_context_test=har_ctx_test,
    )

    # Serving bundle (training.artifacts): weights, config, target scale, normaliser, calibration.
    # Written for run-context runs by default, or whenever save_artifacts=True.
    if save_artifacts or (save_artifacts is None and run_context is not None):
        from neural_trade.training.artifacts import ArtifactBundle

        out_dir = cfg.ARTIFACTS_DIR
        ArtifactBundle.from_result(result).save(out_dir)
        result.artifacts_dir = str(out_dir)
        logger.info(f"Artifact bundle written to {out_dir}")
    return result
