"""NT-328 (D-074): the live panel against a REAL tiny CPU training, started from the notebook session.

One run does all the work (a training costs a graph trace): the panel's data grows while the run trains, Pause holds the
training until Resume, Stop ends it early and the run records that the user stopped it, and the monitor's two new files
(``steps.jsonl``, ``probe.jsonl``) carry what the live views draw.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pytest

from neural_trade.telemetry.run_view import RunView
from neural_trade.visualization import live_training as L
from neural_trade.visualization import theme as T

pytestmark = pytest.mark.slow

EPOCHS = 8


def _wait(cond, timeout, step=0.2):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(step)
    return False


@pytest.fixture(scope="module")
def trained(tmp_path_factory, synthetic_bars):
    from neural_trade.core.config import Config
    from neural_trade.experiments.run_context import RunContext
    from neural_trade.notebook import TrainingSession
    from neural_trade.notebook.live_panel import LivePanel

    tmp = tmp_path_factory.mktemp("live")
    csv = tmp / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    cfg = Config(EPOCHS=EPOCHS, BATCH_SIZE=16, MAX_SEQUENCE_COUNT=1500, CSV_PATH=str(csv), CALLBACKS=["early_stopping"],
                 INPUT_SERIES=["close"], INDICATOR_FAMILIES={}, MA_SPANS=[5],
                 MACD_SETTINGS=[{"fast": 12, "slow": 26, "signal": 9}], RSI_PERIODS=[14], BB_PERIODS=[20],
                 VARIANCE_CONTEXT=False)
    ctx = RunContext.create(cfg, root=tmp / "runs", tags=["notebook"])
    session = TrainingSession(ctx.config, run_context=ctx, epochs=EPOCHS, calibrate=False)
    panel = LivePanel(ctx.run_dir, session=session)
    log = {}

    def grew(n):
        panel.refresh()
        return len(panel.view.steps) >= n

    session.start()
    try:
        # (1) the panel's data grows while the run trains
        assert _wait(lambda: grew(2), 600), "no step loss was logged"
        log["running_at_first_data"] = session.running
        n1 = len(panel.view.steps)
        assert _wait(lambda: grew(n1 + 1), 600)
        log["steps_grew_while_running"] = session.running and len(panel.view.steps) > n1
        assert _wait(lambda: panel.refresh() is not None and len(panel.view.probe) >= 1, 900), "no epoch finished"
        log["epochs_seen_while_running"] = len(panel.view.rows)
        log["state_while_training"] = panel.view.state()[0]
        # (2) Pause holds the training: no step loss is appended until Resume
        panel.pause()
        time.sleep(2.0)                           # the batch in flight finishes, then the training thread waits
        panel.refresh()
        held = len(panel.view.steps)
        time.sleep(4.0)
        panel.refresh()
        log["held"] = (held, len(panel.view.steps))
        log["status_paused"] = session.status
        log["state_paused"] = panel.view.state()[0]
        # (3) Resume continues it
        panel.resume()
        assert _wait(lambda: grew(held + 1), 600), "no step after Resume"
        log["resumed"] = True
        # (4) Stop ends it early; the run is still evaluated and records that the user stopped it
        panel.stop()
        result = session.wait(timeout=900)
        panel.refresh()
        log["result"] = result is not None
    finally:
        session.stop()
        session.wait(timeout=900) if session.running else None
    return panel, session, ctx, log


def test_the_panel_s_data_grows_while_the_run_trains(trained):
    _, _, _, log = trained
    assert log["running_at_first_data"] and log["steps_grew_while_running"]
    assert log["state_while_training"] == "training"
    assert log["epochs_seen_while_running"] >= 1, "an epoch row reached the panel before the run ended"


def test_pause_holds_the_training_until_resume(trained):
    _, session, _, log = trained
    before, after = log["held"]
    assert before == after, f"step losses kept coming while paused: {before} -> {after}"
    assert log["status_paused"] == "paused" and log["state_paused"] == "paused"
    assert log["resumed"], "the training continued after Resume"


def test_stop_ends_the_training_early_and_the_run_records_that_the_user_stopped_it(trained):
    panel, session, ctx, log = trained
    assert log["result"] and session.status == "stopped early - evaluated"
    assert len(session.history) < EPOCHS, "Stop ended the training before the last epoch"
    status = json.loads((ctx.run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["stopped_by_user"] is True and status["stopped_after_epochs"] == len(session.history)
    actions = [json.loads(ln)["action"] for ln in (ctx.run_dir / "control.jsonl").read_text().splitlines()]
    assert actions == ["pause", "resume", "stop", "stopped"]
    assert panel.view.state()[0] == "stopped by user"
    assert "stopped by the user" in L.status_html(panel.view)


def test_the_monitor_files_carry_what_the_views_draw(trained):
    panel, _, _, _ = trained
    v = panel.view
    steps = [s["step"] for s in v.steps]
    assert steps and steps == sorted(steps) and all(s["batch"] % 10 == 0 for s in v.steps)   # a window every 10 batches
    assert all(np.isfinite(s["loss"]) for s in v.steps if s["loss"] is not None)
    p = v.probe[0]
    assert set(p["p_up"]) == {"h0", "h1", "h2"} and len(p["p_up_edges"]) == 21 and len(p["p_up"]["h0"]) == 20
    assert len(p["log10_sigma_edges"]) == 31 and len(p["log10_sigma_ratio"]["h1"]) == 30
    assert sum(p["p_up"]["h0"]) == sum(p["log10_sigma_ratio"]["h0"]) > 0, "both histograms count the probe batch"
    assert "probe/gru_saturation" in p["stats"] and "gru_abs_q" in p
    assert len(v.probe) >= 1


def test_every_view_draws_on_the_stopped_run_without_an_empty_panel(trained):
    panel, _, _, _ = trained
    for title, fig in panel.figures().items():
        assert T.empty_panels(fig) == [], title
    assert not [a for a in panel.figures()["P(up) and sigma"].layout.annotations if "not logged" in (a.text or "")]


def test_the_view_attaches_to_the_finished_run_from_a_second_reader(trained):
    _, _, ctx, _ = trained
    again = RunView(ctx.run_dir)                      # a fresh reader reads the whole run from the start
    assert again.state()[0] == "stopped by user" and len(again.rows) >= 1 and len(again.steps) >= 1
