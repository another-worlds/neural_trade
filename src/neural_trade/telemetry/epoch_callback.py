"""The per-epoch telemetry callback (plan section C3): the Keras side of ``telemetry/epoch_logger.py``.

Moved here from ``epoch_logger.py`` unchanged (NT-131), so that reading a run's ``metrics.jsonl`` needs no TensorFlow.
The record format, the files and their meaning are described in ``epoch_logger.py``.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import tensorflow as tf

from neural_trade.core.indicator_periods import PERIOD_INIT_FILE, configured_periods
from neural_trade.telemetry.epoch_logger import _plain

_log = logging.getLogger(__name__)


class JsonlEpochLogger(tf.keras.callbacks.Callback):
    """Also writes ``period_init.json`` when training begins: the learned indicator periods before the
    first step (metrics.jsonl rows are logged at epoch ends, so its first row is already one epoch
    in), and ``matches_config`` - false after a warm start from earlier weights."""

    def __init__(self, out_dir, indicator_layer=None, run_id: Optional[str] = None):
        super().__init__()
        self.out_dir = Path(out_dir)
        self.indicator_layer = indicator_layer
        self.run_id = run_id
        self.n_errors = 0
        self._t_train = self._t_epoch = None
        self._steps = 0
        self._init_written = False

    @property
    def metrics_path(self) -> Path:
        return self.out_dir / "metrics.jsonl"

    @property
    def status_path(self) -> Path:
        return self.out_dir / "status.json"

    @property
    def period_init_path(self) -> Path:
        return self.out_dir / PERIOD_INIT_FILE

    def _safe(self, fn, *args):
        try:
            return fn(*args)
        except Exception:  # telemetry never takes training down
            self.n_errors += 1
            _log.warning("JsonlEpochLogger: telemetry write failed", exc_info=True)
            return None

    def _layer(self):
        return self.indicator_layer or getattr(self.model, "_indicator_layer", None)

    def on_train_begin(self, logs=None):
        self._t_train = time.time()
        self._safe(self.out_dir.mkdir, 0o777, True, True)
        if not self._init_written:          # once per logger: the start of this training
            self._init_written = True
            self._safe(self._write_period_init)

    def _write_period_init(self):
        layer = self._layer()
        if layer is None or not hasattr(layer, "get_learned_parameters"):
            return
        periods = {k: _plain(v) for k, v in layer.get_learned_parameters().items()}
        configured = configured_periods(getattr(layer, "config", None))
        matches = None
        if configured:   # float32 round trip of the initial logit: equal to ~1e-6
            matches = all(k in configured and v is not None and abs(v - configured[k]) <= 1e-3 * configured[k]
                          for k, v in periods.items())
        rec = {"run_id": self.run_id, "time": time.time(), "periods": periods, "configured": configured or None,
               "matches_config": matches}
        self.period_init_path.write_text(json.dumps(rec, indent=2, allow_nan=False), encoding="utf-8")

    def on_epoch_begin(self, epoch, logs=None):
        self._t_epoch = time.time()
        self._steps = 0

    def on_train_batch_end(self, batch, logs=None):
        self._steps += 1

    def _record(self, epoch, logs) -> Dict[str, Any]:
        rec: Dict[str, Any] = {"epoch": int(epoch), "run_id": self.run_id, "time": time.time()}
        rec.update({k: _plain(v) for k, v in (logs or {}).items()})
        model = self.model
        for name, opt in (("lr", getattr(model, "optimizer", None)),
                          ("lr_indicator", getattr(model, "indicator_optimizer", None))):
            if opt is not None:
                rec[name] = _plain(tf.keras.backend.get_value(opt.learning_rate))
        if hasattr(model, "get_lambda_values"):
            rec.update({k: _plain(v) for k, v in model.get_lambda_values().items()})
        layer = self._layer()
        if layer is not None and hasattr(layer, "get_learned_parameters"):
            rec.update({f"period/{k}": _plain(v) for k, v in layer.get_learned_parameters().items()})
        dt = time.time() - (self._t_epoch or time.time())
        rec["epoch_seconds"] = dt
        rec["sec_per_step"] = dt / self._steps if self._steps else None
        # Training batches this epoch (NT-037, D-026 QA repair round 1 fix 2): lets a report turn
        # grad_clip_steps_* into a SHARE of steps clipped, not just a raw count.
        rec["n_steps"] = self._steps
        return rec

    def _write(self, rec):
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, allow_nan=False) + "\n")

    def _write_status(self, rec, done=False):
        status = {"run_id": self.run_id, "epochs_completed": rec.get("epoch", -1) + 1, "done": done,
                  "sec_per_step": rec.get("sec_per_step"), "n_errors": self.n_errors,
                  "elapsed_seconds": time.time() - (self._t_train or time.time()),
                  "val_loss": rec.get("val_loss")}
        self.status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    def on_epoch_end(self, epoch, logs=None):
        rec = self._safe(self._record, epoch, logs) or {"epoch": int(epoch)}
        self._safe(self._write, rec)
        self._safe(self._write_status, rec)
        self._last = rec

    def on_train_end(self, logs=None):
        self._safe(self._write_status, getattr(self, "_last", {"epoch": -1}), True)
