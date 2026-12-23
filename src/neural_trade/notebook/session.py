"""TrainingSession: train in a background thread with Pause / Resume / Stop and live curves.

Jupyter processes widget events (button clicks) only while no cell is executing, so a training
loop that blocks its cell can never be paused or stopped from a button. The session runs
``train_and_evaluate`` in a thread and returns control to the notebook at once; a Keras callback
checks the pause/stop events after every batch and redraws the curves after every epoch.

    session = TrainingSession(cfg, run_context=ctx, epochs=20)
    display(session.widget())
    session.start()
    ...
    result = session.wait()          # blocks until training (and evaluation) finished

Stop ends training after the current batch; evaluation, calibration and the artifact bundle
still run, so a stopped run is a complete, usable run. Every Pause / Resume / Stop is appended to the run
directory's ``control.jsonl`` and a stopped run's ``status.json`` gets ``stopped_by_user`` (NT-328), which the
live training panel (``notebook/live_panel.py``) shows.

Only a Stop that ended the training early counts as one (NT-342). A Stop pressed after fit ended (while the run is
"evaluating") cannot shorten anything: it is recorded as ``stop_after_fit`` and the run stays "finished". A Stop that
no batch applied before fit ended on its own (pressed during the last epoch's validation, or on its very last batch)
is recorded as ``stop_unused`` after the ``stop``, so the panel does not wait in "stopping".

A session trains once (NT-138). A second :meth:`start` raises instead of training again, so :meth:`wait` can only
ever return this session's one result (or re-raise its one error); and :meth:`start` refuses a run context whose
directory already holds a ``metrics.jsonl``, so two trainings never write into one run. To train again, make a new
``TrainingSession`` on a new run context (``RunContext.create``).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from neural_trade.core.horizons import keys_for
from neural_trade.notebook._display import show

logger = logging.getLogger(__name__)

_QUIET_CALLBACKS = ("tqdm_progress",)   # console progress bars would print into whichever cell is active


class _ThreadLogHandler(logging.Handler):
    """Routes one thread's log records to a widget; other threads are unaffected."""

    def __init__(self, sink, thread_ident_getter):
        super().__init__()
        self._sink, self._ident = sink, thread_ident_getter
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record):
        if record.thread == self._ident():
            try:
                self._sink(self.format(record) + "\n")
            except Exception:  # never let the UI break training
                self.handleError(record)


class ThreadWarnings(logging.Handler):
    """Collects the WARNING+ records one thread logs, so the cell that waits for the thread can re-emit them.

    A background thread's log records go to the log widget only; its warnings (for example "CalibrationPipeline
    fit FAILED") never reached the cell that waited on it, so a degraded run looked clean (PR #15 note on
    NT-034). :meth:`replay` hands the records to their loggers from the calling thread, once."""

    def __init__(self, thread_ident_getter):
        super().__init__(level=logging.WARNING)
        self._ident = thread_ident_getter
        self.records: List[logging.LogRecord] = []

    def emit(self, record):
        if record.thread == self._ident():
            self.records.append(record)

    def replay(self) -> int:
        """Re-emit the collected records through their own loggers; returns how many (and forgets them)."""
        records, self.records = self.records, []
        for rec in records:
            logging.getLogger(rec.name).handle(rec)
        return len(records)


class _NotThreadFilter(logging.Filter):
    def __init__(self, thread_ident_getter):
        super().__init__()
        self._ident = thread_ident_getter

    def filter(self, record):
        return record.thread != self._ident()


class TrainingSession:
    def __init__(self, config, *, run_context=None, epochs: Optional[int] = None, calibrate: bool = True,
                 fit_calibration: bool = True, save_artifacts: bool = True, extra_callbacks=None,
                 redraw_every_batches: int = 25):
        self.config = config
        self.run_context = run_context
        self.epochs = int(epochs if epochs is not None else config.EPOCHS)
        self.calibrate, self.fit_calibration, self.save_artifacts = calibrate, fit_calibration, save_artifacts
        self.extra_callbacks = list(extra_callbacks or [])
        self.redraw_every = max(1, int(redraw_every_batches))
        self.history: List[Dict[str, float]] = []
        self.batch_points: List[tuple] = []      # (fractional epoch, running-mean train loss)
        self.val_points: List[tuple] = []        # (epoch end, val loss)
        # (fractional epoch, {h: (share of up calls, true up-rate, balanced accuracy)}), running over the epoch
        self.batch_dir_points: List[tuple] = []
        self.n_val: Optional[int] = None         # validation samples (set by the trainer on the model)
        self.status = "ready"
        self.result = None
        self.error: Optional[BaseException] = None
        self._pause = threading.Event()
        self._stop = threading.Event()
        self._fit_done = threading.Event()       # Keras fit ended (on_train_end): evaluation, calibration, bundle follow
        self._stopped_early = False               # the callback applied a Stop before the last batch of the last epoch
        self._done = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._warnings = ThreadWarnings(lambda: self._thread.ident if self._thread else None)
        self._w = None
        self._alarm_view = None

    # ------------------------------------------------------------------ controls (safe to call from anywhere)
    def pause(self):
        if self.status == "training":
            self._pause.set()
            self._set_status("paused")
            self._record_control("pause")

    def resume(self):
        if self._pause.is_set():
            self._pause.clear()
            self._set_status("training")
            self._record_control("resume")

    def stop(self):
        if self._fit_done.is_set() and self.status == "evaluating":
            # the training is over: a Stop cannot shorten it, and the run is not "stopped early" (NT-342)
            if not self._stop.is_set():
                self._record_control("stop_after_fit")
            return
        already = self._stop.is_set()
        live = self.status in ("training", "paused", "ready")
        self._stop.set()
        self._pause.clear()
        if live:
            self._set_status("stopping")
        if live and not already:               # a Stop on a run that is already over records nothing: no "stopping" forever
            self._record_control("stop")

    @property
    def stopped_by_user(self) -> bool:
        """True when the user pressed Stop before the training ended (see :attr:`stopped_early` for whether it took effect)."""
        return self._stop.is_set()

    @property
    def stopped_early(self) -> bool:
        """True when a Stop ended the training before its last batch (the run is then labelled stopped by the user)."""
        return self._stopped_early

    def _record_control(self, action: str, **extra) -> None:
        """Append one control event to ``<run dir>/control.jsonl`` (telemetry: never raises)."""
        run_dir = getattr(self.run_context, "run_dir", None)
        if run_dir is None:
            return
        try:
            with open(Path(run_dir) / "control.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.time(), "action": action, "epochs_completed": len(self.history),
                                    **extra}) + "\n")
        except Exception:
            logger.warning("could not record the %s in control.jsonl", action, exc_info=True)

    def _record_stop_in_status(self) -> None:
        run_dir = getattr(self.run_context, "run_dir", None)
        if run_dir is None or not self._stopped_early:
            return
        path = Path(run_dir) / "status.json"
        try:
            status = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            status.update(stopped_by_user=True, stopped_after_epochs=len(self.history))
            path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        except Exception:
            logger.warning("could not record the user stop in %s", path, exc_info=True)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> "TrainingSession":
        """Train in a background thread; returns at once. Raises RuntimeError when this session was started before
        (it trains once) or when its run directory already holds a training record (``metrics.jsonl``)."""
        if self._thread is not None:
            state = "is already training" if self.running else f"has already trained (status: {self.status})"
            raise RuntimeError(f"this session {state}; a TrainingSession trains once. To train again, make a new "
                               "TrainingSession on a new run context (RunContext.create), so that the new training "
                               "gets its own run directory")
        run_dir = getattr(self.run_context, "run_dir", None)
        if run_dir is not None and (Path(run_dir) / "metrics.jsonl").exists():
            raise RuntimeError(f"the run directory {run_dir} already holds a training record (metrics.jsonl): a "
                               "second training would mix its epochs into it. Make a new run context "
                               "(RunContext.create) and a new TrainingSession on it")
        self._thread = threading.Thread(target=self._run, name="neural_trade-training", daemon=True)
        self._thread.start()
        return self

    def wait(self, timeout: Optional[float] = None):
        """Block until the run finished; returns the TrainResult (re-raises a training error). The thread's
        WARNING+ log records are re-emitted here, in the waiting cell, once the run finished. With a ``timeout``
        that ran out it returns None (the result is not there yet). Raises RuntimeError before :meth:`start`."""
        if self._thread is None:
            raise RuntimeError("this session has not been started: call start() first")
        if self._done.wait(timeout):
            self._warnings.replay()
        if self.error is not None:
            raise self.error
        return self.result

    def _run(self):
        from neural_trade.training.trainer import train_and_evaluate

        pkg_logger = logging.getLogger("neural_trade")
        ident = lambda: self._thread.ident if self._thread else None  # noqa: E731
        handler = _ThreadLogHandler(self._log, ident)
        quiet = _NotThreadFilter(ident)
        pkg_logger.addHandler(handler)
        pkg_logger.addHandler(self._warnings)
        for h in pkg_logger.handlers:
            if h is not handler and h is not self._warnings:
                h.addFilter(quiet)
        cfg = self.config
        names = [c for c in (getattr(cfg, "CALLBACKS", None) or []) if c not in _QUIET_CALLBACKS]
        try:
            cfg = cfg.copy().override(CALLBACKS=names) if names != list(cfg.CALLBACKS) else cfg
            if self.run_context is not None:
                self.run_context.config.override(CALLBACKS=names)
                cfg = self.run_context.config
            self._set_status("training")
            self.result = train_and_evaluate(
                config=cfg, run_context=self.run_context, epochs=self.epochs, force=True,
                calibrate=self.calibrate, fit_calibration=self.fit_calibration,
                save_artifacts=self.save_artifacts, extra_callbacks=[self._callback()] + self.extra_callbacks)
            self._record_stop_in_status()
            if self._stopped_early:
                self._record_control("stopped", served_epoch=getattr(self.result, "weights_epoch", None))
            elif self._stop.is_set():          # pressed, but fit ended on its own first: the run trained every epoch
                self._record_control("stop_unused")
            if self.run_context is not None:
                from neural_trade.serving.indicator_report import write_indicator_report

                write_indicator_report(self.run_context.run_dir)
            self._set_status("stopped early - evaluated" if self._stopped_early else "finished")
        except BaseException as exc:  # surfaced by wait()
            self.error = exc
            self._record_control("failed", error=f"{type(exc).__name__}: {exc}"[:300])
            self._set_status(f"failed: {exc!r}"[:200])
            logger.exception("training failed")
        finally:
            pkg_logger.removeHandler(handler)
            pkg_logger.removeHandler(self._warnings)
            for h in pkg_logger.handlers:
                h.removeFilter(quiet)
            self._done.set()
            self._redraw()

    # ------------------------------------------------------------------ the Keras hook
    def _callback(self):
        import tensorflow as tf

        session = self

        class _SessionCallback(tf.keras.callbacks.Callback):
            def __init__(self):
                super().__init__()
                self._supports_tf_logs = True
                self._t0 = time.time()

            def on_epoch_begin(self, epoch, logs=None):
                self._t0 = time.time()
                self._epoch = epoch
                session._progress(epoch, 0, (self.params or {}).get("steps"))

            def on_train_batch_end(self, batch, logs=None):
                while session._pause.is_set() and not session._stop.is_set():
                    time.sleep(0.2)
                if session._stop.is_set() and not self.model.stop_training:
                    self.model.stop_training = True
                    params = getattr(self, "params", None) or {}      # absent when no fit set it (a bare callback)
                    steps, epochs = params.get("steps"), params.get("epochs", session.epochs)
                    last = (getattr(self, "_epoch", 0) + 1 >= (epochs or 0)) and bool(steps) and batch + 1 >= steps
                    session._stopped_early = session._stopped_early or not last   # the last batch: nothing was cut
                if batch % session.redraw_every == 0:
                    steps = (self.params or {}).get("steps")
                    loss = (logs or {}).get("loss")
                    if loss is not None and steps:
                        session.batch_points.append((len(session.history) + (batch + 1) / steps, float(loss)))
                    if batch > 0 and steps:   # batch 0 holds one sampled step: too few for a rate
                        self._direction_point(len(session.history) + (batch + 1) / steps)
                    session._progress(len(session.history), batch + 1, steps)
                    session._redraw_batches()

            def on_train_end(self, logs=None):
                session._fit_done.set()
                if session.status in ("training", "paused", "stopping"):
                    session._set_status("evaluating")

            def _direction_point(self, x):
                """The running share of up calls per horizon over this epoch (the class-collapse signal), from
                the model's training accumulators (sampled every TRAIN_METRICS_EVERY steps). Never raises."""
                fn = getattr(self.model, "train_epoch_logs", None)
                if not callable(fn):
                    return
                try:
                    d = fn()
                    session.batch_dir_points.append((x, {h: (d.get(f"train_pred_up_rate_{h}"),
                                                             d.get(f"train_true_up_rate_{h}"),
                                                             d.get(f"train_dir_bal_acc_{h}"))
                                                         for h in keys_for(session.config)}))
                except Exception:  # the live strip must never break training
                    logger.debug("running direction metrics unavailable", exc_info=True)

            def on_epoch_end(self, epoch, logs=None):
                if session.n_val is None:
                    n_val = getattr(self.model, "n_val_samples", None)
                    session.n_val = int(n_val) if isinstance(n_val, (int, float)) and n_val > 0 else None
                row = {"epoch": epoch, "seconds": time.time() - self._t0}
                row.update({k: float(v) for k, v in (logs or {}).items()})
                session.history.append(row)
                if "val_loss" in row:
                    session.val_points.append((epoch + 1, row["val_loss"]))
                session._redraw()

        return _SessionCallback()

    def epoch_rows(self) -> List[Dict[str, float]]:
        """Per-epoch rows: the session's Keras logs merged with the run's metrics.jsonl (which adds
        the learning rates, the learned periods and the epoch timing) when the run logs one."""
        rows = [dict(r) for r in self.history]
        path = self.run_context.path("metrics.jsonl") if self.run_context is not None else None
        if path is not None and path.exists():
            from neural_trade.telemetry.epoch_logger import read_metrics

            try:
                logged = {int(r["epoch"]): r for r in read_metrics(path) if "epoch" in r}
            except (OSError, ValueError):
                logged = {}
            rows = [{**r, **logged.get(int(r["epoch"]), {})} for r in rows]
        return rows

    # ------------------------------------------------------------------ the training record
    @property
    def served_epoch(self) -> Optional[int]:
        """The 1-based epoch whose weights were evaluated and bundled (None until training finished)."""
        return getattr(self.result, "weights_epoch", None) if self.result is not None else None

    def _display_kw(self) -> dict:
        """What the dashboard needs beyond the rows: the served epoch (after training; before, the
        dashboard shows the epoch that will be restored), the validation size (chance bands) and the
        bundle metadata (loss weights calibrated at the outer level)."""
        from neural_trade.visualization.training_dashboard import run_meta

        meta = None
        if self.result is not None:
            src = getattr(self.run_context, "run_dir", None) or getattr(self.result, "artifacts_dir", None)
            meta = run_meta(src)
        n_val = self.n_val
        fold = getattr(self.result, "fold", None) if self.result is not None else None
        if fold is not None and getattr(fold, "val", None) is not None:
            n_val = len(fold.val)
        return dict(weights_epoch=self.served_epoch, n_val=n_val, meta=meta)

    def curves_figure(self):
        """The training dashboard as a plain figure (for a static cell output after training)."""
        from neural_trade.visualization.training_dashboard import training_dashboard_figure

        return training_dashboard_figure(self.epoch_rows(), self._config_for_display(), **self._display_kw())

    def health_html(self, *, table: bool = True) -> str:
        """The training-health tiles (served epoch, convergence, per-horizon verdicts against their chance
        bands, collapse, gradients ...) and, with ``table``, the exact numbers at the served epoch."""
        from neural_trade.visualization.training_dashboard import training_health_html

        return training_health_html(self.epoch_rows(), self._config_for_display(), table=table, **self._display_kw())

    def epoch_table_html(self) -> str:
        """Every loss term (with its weight and share) and every direction metric at the served epoch."""
        from neural_trade.visualization.training_dashboard import epoch_table_html

        return epoch_table_html(self.epoch_rows(), self._config_for_display(), **self._display_kw())

    def direction_figure(self):
        """Accuracy, sensitivity / specificity, F1, Brier and mean P(up) per horizon, against no-skill references."""
        from neural_trade.visualization.training_dashboard import direction_detail_figure

        return direction_detail_figure(self.epoch_rows(), self._config_for_display(), **self._display_kw())

    def loss_terms_figure(self):
        """Each loss term per horizon on its own axis."""
        from neural_trade.visualization.training_dashboard import loss_terms_figure

        kw = self._display_kw()
        kw.pop("n_val")
        return loss_terms_figure(self.epoch_rows(), self._config_for_display(), **kw)

    def batch_figure(self):
        """The batch-by-batch strip (loss and the running share of up calls), for the static record."""
        from neural_trade.visualization.training_dashboard import batch_loss_figure

        return batch_loss_figure(self.batch_points, self.val_points, dir_points=self.batch_dir_points or None)

    def _config_for_display(self):
        cfg = self.config.copy() if hasattr(self.config, "copy") else self.config
        if hasattr(cfg, "override"):
            cfg.override(EPOCHS=self.epochs)
        return cfg

    def history_frame(self):
        """One row per epoch (1-based) with the headline train/val metrics for every horizon."""
        import pandas as pd

        cols = ["epoch", "seconds", "loss", "val_loss", "lr_used", "lr"]
        for h in keys_for(self.config):
            cols += [f"val_dir_mcc_{h}", f"train_dir_mcc_{h}", f"val_gauss_dir_mcc_{h}", f"val_dir_bal_acc_{h}",
                     f"val_dir_brier_{h}", f"val_dir_ece_{h}", f"val_pit_ks_{h}", f"val_pred_up_rate_{h}"]
        cols += ["val_point_loss", "val_dir_loss", "val_nll_loss", "val_crps_loss",
                 "val_proper_scores",                  # NT-103: logged only when EPOCH_SELECT_METRIC is proper_scores
                 "grad_global_norm", "nonfinite_grad_steps"]
        df = pd.DataFrame(self.epoch_rows())
        df = df[[c for c in cols if c in df.columns]]
        if "epoch" in df.columns:
            df = df.assign(epoch=df["epoch"].astype(int) + 1)
        return df

    # ------------------------------------------------------------------ widgets
    def widget(self):
        """Buttons, status, progress, live curves and the log (build once, display anywhere)."""
        import ipywidgets as w

        if self._w is not None:
            return self._w["box"]
        pause = w.Button(description="Pause", icon="pause", layout=w.Layout(width="110px"))
        resume = w.Button(description="Resume", icon="play", layout=w.Layout(width="110px"))
        stop = w.Button(description="Stop", icon="stop", button_style="danger", layout=w.Layout(width="110px"))
        pause.on_click(lambda _: self.pause())
        resume.on_click(lambda _: self.resume())
        stop.on_click(lambda _: self.stop())
        status = w.HTML()
        epochs = w.IntProgress(min=0, max=self.epochs, description="Epochs", layout=w.Layout(width="45%"))
        batches = w.IntProgress(min=0, max=1, description="Batch", layout=w.Layout(width="45%"))
        batch_curve = w.Output(layout=w.Layout(min_height="240px"))
        curves = w.Output(layout=w.Layout(min_height="420px"))
        table = w.HTML()
        alarms = w.HTML()          # the training monitor's alarm strip (NT-328); the full panel is notebook 10
        log = w.Output(layout=w.Layout(max_height="220px", overflow="auto", border="1px solid #8884"))
        box = w.VBox([w.HBox([pause, resume, stop, status]), w.HBox([epochs, batches]), alarms, table, batch_curve, curves,
                      w.Accordion(children=[log], titles=("Log",))])
        self._w = dict(box=box, status=status, epochs=epochs, batches=batches, curves=curves, table=table, log=log, alarms=alarms,
                       batch_curve=batch_curve, last_batch_draw=0.0)
        self._set_status(self.status)
        return box

    def _set_status(self, text):
        self.status = text
        if self._w is not None:
            color = {"training": "#15803d", "paused": "#b45309", "stopping": "#b91c1c"}.get(text, "#6b7280")
            self._w["status"].value = f"<b style='color:{color};margin-left:12px'>{text}</b>"

    def _log(self, text):
        if self._w is not None:
            self._w["log"].append_stdout(text)

    def _progress(self, epoch, batch, steps):
        if self._w is None:
            return
        self._w["epochs"].value = min(epoch, self.epochs)
        if steps:
            self._w["batches"].max = int(steps)
        self._w["batches"].value = int(batch)

    def _update_alarm_strip(self) -> None:
        """The alarm strip from the run directory's alarms.jsonl (incremental read; never raises)."""
        run_dir = getattr(self.run_context, "run_dir", None)
        if self._w is None or run_dir is None:
            return
        try:
            from neural_trade.telemetry.run_view import RunView
            from neural_trade.visualization.live_training import alarm_strip_html

            if self._alarm_view is None:
                self._alarm_view = RunView(run_dir)
            else:
                self._alarm_view.refresh()
            self._w["alarms"].value = alarm_strip_html(self._alarm_view)
        except Exception:
            logger.debug("alarm strip unavailable", exc_info=True)

    def _redraw(self):
        self._update_alarm_strip()
        if self._w is None or not self.history:
            return
        self._w["epochs"].value = min(len(self.history), self.epochs)
        # state updates: never published to the executing cell (see notebook._display)
        show(self._w["curves"], self.curves_figure())
        self._w["table"].value = self.health_html()
        self._redraw_batches(force=True)

    def _redraw_batches(self, force: bool = False):
        """The batch-by-batch loss strip; at most every 2 s so drawing never slows training."""
        if self._w is None or not self.batch_points:
            return
        now = time.time()
        if not force and now - self._w["last_batch_draw"] < 2.0:
            return
        from neural_trade.visualization.training_dashboard import batch_loss_figure

        self._w["last_batch_draw"] = now
        self._update_alarm_strip()
        show(self._w["batch_curve"], batch_loss_figure(self.batch_points, self.val_points,
                                                       dir_points=self.batch_dir_points or None))
