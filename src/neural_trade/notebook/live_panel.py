"""The live training panel (NT-328, D-074): anomalies visible within the first minutes of a run.

The owner's lost panel let a person see a bad run at once and iterate in minutes. This is it again, rebuilt on
today's signals and on the training monitor's alarms (NT-327). It attaches to ANY run directory, running or
finished (a notebook-01 run, an experiment-engine cell, a run another process trains), and refreshes while the run
trains:

    panel = LivePanel.attach("runs/<id>")          # or LivePanel.attach() for the newest notebook run
    display(panel.widget())                       # tabs: losses, gradients, saturation, distributions, baselines, alarms
    panel.watch()                                 # redraw every few seconds until the run is done

A run started from the notebook has controls (Pause / Resume / Stop, backed by :class:`TrainingSession`):

    panel = LivePanel.launch(cfg, "runs")         # starts the training in a thread, with the controls
    display(panel.widget()); panel.watch()
    panel.session.wait()

The panel only reads the run directory (:class:`neural_trade.telemetry.run_view.RunView`); the figures are in
``visualization/live_training.py``. A view whose signal the run did not log says why instead of drawing nothing.
Refreshing never touches the training: the reading is incremental and runs in the panel's own thread.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Dict, Optional

from neural_trade.notebook._display import show
from neural_trade.telemetry.run_view import RunView, find_runs

logger = logging.getLogger(__name__)

#: tab title -> LivePanel method name
VIEWS = {"Alarms": "alarms_figure", "Losses": "losses_figure", "Gradients and LR": "gradients_figure",
         "Saturation": "saturation_figure", "P(up) and sigma": "distributions_figure",
         "Against baselines": "baselines_figure"}
_DONE_STATES = ("finished", "stopped by user", "stopped by alarm", "failed", "stalled")


def newest_notebook_run(runs_dir="runs") -> Path:
    """The newest run directory a notebook trained (``meta.json`` tag ``notebook``); else the newest run of any kind.
    A run that is still training counts: it has no serving bundle yet."""
    import json

    root = Path(runs_dir)
    cands = find_runs(root, include_engine=False, limit=200)
    for d in cands:
        try:
            tags = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("tags") or []
        except (OSError, ValueError):
            tags = []
        if "notebook" in tags:
            return d
    cands = cands or find_runs(root, include_engine=True, limit=200)
    if not cands:
        raise FileNotFoundError(f"no run directory with training logs under {root.resolve()}: train one first "
                                "(notebook 01_train_and_monitor) or pass RUN_DIR")
    return cands[0]


class LivePanel:
    def __init__(self, run_dir, *, session=None, refresh_seconds: float = 5.0, stale_after: float = 300.0):
        self.view = RunView(run_dir, stale_after=stale_after)
        self.session = session
        self.refresh_seconds = float(refresh_seconds)
        self._w: Optional[dict] = None
        self._stop_watch = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._drawn: Dict[str, int] = {}          # tab -> the refresh counter it was last drawn at
        self._changes = 0                          # counts refreshes that found new data

    # ------------------------------------------------------------------ construction
    @classmethod
    def attach(cls, run_dir=None, runs_dir="runs", **kw) -> "LivePanel":
        """Attach to ``run_dir`` (any run directory, running or finished), else to the newest notebook run."""
        return cls(run_dir if run_dir else newest_notebook_run(runs_dir), **kw)

    @classmethod
    def launch(cls, config, runs_dir="runs", *, epochs: Optional[int] = None, calibrate: bool = True,
               tags=("notebook",), **kw) -> "LivePanel":
        """Start a training in a background thread (the notebook stays responsive) and attach to its run directory.
        The panel has Pause / Resume / Stop (``panel.session``). GPU rules apply (docs/RUNBOOK.md)."""
        from neural_trade.experiments.run_context import RunContext
        from neural_trade.notebook.session import TrainingSession

        ctx = RunContext.create(config, root=runs_dir, tags=list(tags))
        session = TrainingSession(ctx.config, run_context=ctx, epochs=epochs, calibrate=calibrate)
        session.start()
        return cls(ctx.run_dir, session=session, **kw)

    # ------------------------------------------------------------------ data
    def refresh(self) -> bool:
        changed = self.view.refresh()
        if changed:
            self._changes += 1
        return changed

    def status_html(self) -> str:
        from neural_trade.visualization.live_training import status_html

        return status_html(self.view)

    def alarm_strip_html(self) -> str:
        from neural_trade.visualization.live_training import alarm_strip_html

        return alarm_strip_html(self.view)

    def alarms_figure(self):
        from neural_trade.visualization.live_training import alarm_figure

        return alarm_figure(self.view)

    def losses_figure(self):
        from neural_trade.visualization.live_training import loss_figure

        return loss_figure(self.view)

    def gradients_figure(self):
        from neural_trade.visualization.live_training import gradient_figure

        return gradient_figure(self.view)

    def saturation_figure(self):
        from neural_trade.visualization.live_training import saturation_figure

        return saturation_figure(self.view)

    def distributions_figure(self):
        from neural_trade.visualization.live_training import distribution_figure

        return distribution_figure(self.view)

    def baselines_figure(self):
        from neural_trade.visualization.live_training import baseline_figure

        return baseline_figure(self.view)

    def figures(self) -> Dict[str, object]:
        """Every view's figure, keyed by its tab title (for a static record of the run)."""
        return {title: getattr(self, method)() for title, method in VIEWS.items()}

    # ------------------------------------------------------------------ controls
    def pause(self):
        if self.session is not None:
            self.session.pause()

    def resume(self):
        if self.session is not None:
            self.session.resume()

    def stop(self):
        if self.session is not None:
            self.session.stop()

    # ------------------------------------------------------------------ widget
    def widget(self):
        """Header (state and counts), the controls, the alarm strip and one tab per view. Build once, display anywhere."""
        import ipywidgets as w

        if self._w is not None:
            return self._w["box"]
        controls = None
        if self.session is not None:
            pause = w.Button(description="Pause", icon="pause", layout=w.Layout(width="100px"))
            resume = w.Button(description="Resume", icon="play", layout=w.Layout(width="100px"))
            stop = w.Button(description="Stop", icon="stop", button_style="danger", layout=w.Layout(width="100px"))
            pause.on_click(lambda _: self.pause())
            resume.on_click(lambda _: self.resume())
            stop.on_click(lambda _: self.stop())
            controls = w.HBox([pause, resume, stop])
        else:
            controls = w.HTML("<span style='color:#898781'>Pause / Resume / Stop exist for runs started from this "
                              "notebook (<code>LivePanel.launch</code>); this run was attached, so the panel only watches.</span>")
        header, strip = w.HTML(), w.HTML()
        outs = {title: w.Output(layout=w.Layout(min_height="300px")) for title in VIEWS}
        tab = w.Tab(children=list(outs.values()), titles=tuple(VIEWS))
        tab.observe(lambda _: self._draw_selected(), names="selected_index")
        box = w.VBox([header, controls, strip, tab])
        self._w = dict(box=box, header=header, strip=strip, tab=tab, outs=outs)
        self._redraw(force=True)
        return box

    def _selected_title(self) -> str:
        return list(VIEWS)[int(self._w["tab"].selected_index or 0)]

    def _draw_selected(self, force: bool = False) -> None:
        if self._w is None:
            return
        title = self._selected_title()
        if not force and self._drawn.get(title) == self._changes:
            return
        self._drawn[title] = self._changes
        try:
            show(self._w["outs"][title], getattr(self, VIEWS[title])())
        except Exception:                      # a figure that cannot be drawn must not break the panel
            logger.exception("live panel: the %s view failed", title)

    def _redraw(self, force: bool = False) -> None:
        if self._w is None:
            return
        self._w["header"].value = self.status_html()
        self._w["strip"].value = self.alarm_strip_html()
        self._draw_selected(force)

    # ------------------------------------------------------------------ polling
    def watch(self, *, interval: Optional[float] = None) -> "LivePanel":
        """Redraw in a background thread every ``interval`` seconds while the run trains. It ends by itself, after one last
        redraw, when the run reaches a final state: finished, stopped by the user, stopped by a hard alarm, failed (a
        launched run whose training raised: the header shows the error) or stalled (an attached run in which no file
        changed for ``stale_after`` seconds, default 300 = 5 min, without ever reporting done). A stalled run that
        resumes needs ``watch()`` again. Safe to call twice."""
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_watch.clear()
        every = float(interval if interval is not None else self.refresh_seconds)

        def loop():
            while not self._stop_watch.is_set():
                try:
                    changed = self.refresh()
                    state = self.view.state()[0]
                    if state == "stalled" and self.session is not None and self.session.running:
                        state = "training"          # our own thread is alive: a long epoch, not a dead run
                    if changed or state in _DONE_STATES or self._w is None:
                        self._redraw()
                    if state in _DONE_STATES and not changed:
                        break
                except Exception:
                    logger.exception("live panel refresh failed")
                self._stop_watch.wait(every)

        self._thread = threading.Thread(target=loop, name="neural_trade-live-panel", daemon=True)
        self._thread.start()
        return self

    def unwatch(self) -> None:
        self._stop_watch.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def update(self) -> "LivePanel":
        """One refresh and redraw now (for a finished run, or without ``watch``)."""
        self.refresh()
        self._redraw(force=True)
        return self


__all__ = ["LivePanel", "VIEWS", "newest_notebook_run"]
