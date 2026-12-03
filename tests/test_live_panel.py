"""NT-328 (D-074): the live training panel's data, views and strips (no training here; see test_live_panel_training.py).

Pinned here: the reader attaches to any run directory and picks up appended lines incrementally (a half-written
line waits for its newline); the run's state is told from its own files; every view draws on a full run with the
horizon colours and the dotted-for-training rule; a signal the run does not log is shown as "not logged" with the
reason, never as an empty panel; the alarm strip and figure carry each alarm's hint; the newest-run picker prefers
a notebook run and finds a run that has no serving bundle yet; the stored runs of the repository open.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from neural_trade.notebook.live_panel import VIEWS, LivePanel, newest_notebook_run
from neural_trade.telemetry.run_view import RunView, find_runs
from neural_trade.visualization import live_training as L
from neural_trade.visualization import theme as T

REPO = Path(__file__).resolve().parent.parent
H = ("h0", "h1", "h2")


def _jl(path: Path, rows, newline=True):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + ("\n" if newline else ""))


def _epoch_row(e: int, *, grad=True, base=True, probe_grad=False):
    r = {"epoch": e, "loss": 6.0 - 0.3 * e, "val_loss": 6.2 - 0.25 * e, "n_steps": 40, "nonfinite_grad_steps": 0.0}
    for i in range(3):
        for k, v in (("point", 0.2), ("dir_loss", 0.69), ("nll", 1.0), ("crps", 0.5), ("soft_ece", 0.1)):
            r[f"{k}_h{i}"] = v + 0.01 * e + 0.005 * i
            r[f"val_{k}_h{i}"] = v + 0.02 * e + 0.005 * i
        r["val_vol_loss"] = 0.05
    for t in ("point", "dir", "nll", "crps", "vol"):
        r[f"contrib_{t}"] = 1.0 + 0.1 * len(t)
        r[f"lambda_{t}"] = 1.0
    r.update(val_t_perp_loss=0.4, val_casimir_loss=0.001 * (e + 1), val_hd_loss=0.04)     # ife, vac, vac_overflow: absent
    r["lambda_pnl"] = 0.1 if e == 0 else 0.5            # one weight moves, one sits at the clamp (config below)
    if grad:
        r.update(grad_global_norm=8.0 - e, grad_norm_max_main=15.0, grad_norm_max_indicator=12.0,
                 grad_clip_steps_main=4.0, grad_clip_steps_indicator=1.0, lr_used=1e-3, lr_indicator_used=5e-3)
    if base:
        for i in range(3):
            r.update({f"val_dir_loss_h{i}": 0.70 - 0.01 * e, f"val_true_up_rate_h{i}": 0.48,
                      f"val_pred_up_rate_h{i}": 0.5, f"train_pred_up_rate_h{i}": 0.5, f"val_dir_brier_h{i}": 0.25,
                      f"val_dir_bal_acc_h{i}": 0.5 + 0.01 * e, f"val_dir_mcc_h{i}": 0.01 * e,
                      f"val_dir_n_h{i}": 3000.0, f"var_at_floor_h{i}": 0.0, f"val_var_at_floor_h{i}": 0.0})
    if probe_grad:
        for t in ("point", "dir", "nll"):
            for g in ("trunk", "head"):
                r[f"probe_grad_share_{t}_{g}"] = 0.3
    return r


def _probe_row(e: int):
    hist = {"p_up": {h: [0] * 8 + [10 + e, 20, 30, 20] + [0] * 8 for h in H},
            "log10_sigma_ratio": {h: [0] * 10 + [5, 30, 40, 20] + [0] * 17 for h in H},
            "p_up_q": {h: [0.4, 0.5, 0.6] for h in H}, "sigma_ratio_q": {h: [0.5, 0.8 - 0.01 * e, 1.1] for h in H},
            "gru_abs_q": [0.2, 0.5, 0.8]}
    stats = {"probe/gru_saturation": 0.01 * e, **{f"probe/p_up_std_{h}": 0.08 for h in H},
             **{f"probe/sigma_ratio_{h}": 0.9 for h in H}}
    return {"epoch": e, "step": 40 * (e + 1), "time": time.time(), "stats": stats,
            "p_up_edges": [i / 20 for i in range(21)], "log10_sigma_edges": [-2 + i * 0.1 for i in range(31)], **hist}


def _alarm(det="gap_growth", sev="soft", step=120, epoch=3):
    return {"detector": det, "severity": sev, "step": step, "epoch": epoch, "value": 2.0, "threshold": 1.5, "op": "gt",
            "cause": "the gap grows: overfitting", "check": "val_loss per epoch; early stopping", "detail": "d", "time": 1.0}


@pytest.fixture
def full_run(tmp_path):
    d = tmp_path / "run_full"
    d.mkdir()
    _jl(d / "metrics.jsonl", [_epoch_row(e, probe_grad=True) for e in range(4)])
    _jl(d / "steps.jsonl", [{"step": 10 * k, "epoch": (10 * k - 1) // 40, "batch": 10 * k, "loss": 6.0 - 0.01 * k}
                            for k in range(1, 17)])
    _jl(d / "probe.jsonl", [_probe_row(e) for e in range(4)])
    _jl(d / "alarms.jsonl", [_alarm(), _alarm("grad_share_low", "skipped", 40, 1)])
    (d / "monitor.json").write_text(json.dumps({"thresholds_path": "gone/never.yaml", "every_steps": 10}))
    (d / "status.json").write_text(json.dumps({"done": True, "epochs_completed": 4, "sec_per_step": 0.2}))
    (d / "config.yaml").write_text("EPOCHS: 4\nHORIZON_STEPS: [10, 15, 20]\nGRAD_CLIP_NORM: 20.0\n"
                                   "CALIB_LAMBDA_MIN: 0.1\nCALIB_LAMBDA_MAX: 20.0\n")
    return d


# ------------------------------------------------------------------------------- the reader
def test_runview_picks_up_appended_lines_and_waits_for_a_half_written_one(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    v = RunView(d)
    assert v.rows == [] and v.steps == [] and v.alarms == []
    _jl(d / "steps.jsonl", [{"step": 10, "loss": 5.0}, {"step": 20, "loss": 4.0}])
    assert v.refresh() and len(v.steps) == 2
    with open(d / "steps.jsonl", "a", encoding="utf-8") as f:          # a line the writer has not finished
        f.write('{"step": 30, "lo')
    assert not v.refresh() and len(v.steps) == 2
    with open(d / "steps.jsonl", "a", encoding="utf-8") as f:
        f.write('ss": 3.0}\n')
    assert v.refresh() and [s["step"] for s in v.steps] == [10, 20, 30]
    assert not v.refresh()                                               # nothing new: no change, no re-read
    _jl(d / "steps.jsonl", [{"step": 40, "loss": 2.0}])
    v.refresh()
    assert len(v.steps) == 4, "each refresh reads only what was appended, the earlier lines are kept"


def test_runview_survives_a_rewritten_file_and_malformed_lines(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    (d / "metrics.jsonl").write_text('{"epoch": 0}\nnot json\n{"epoch": 1}\n', encoding="utf-8")
    v = RunView(d)
    assert [r["epoch"] for r in v.rows] == [0, 1]
    (d / "metrics.jsonl").write_text('{"epoch": 7}\n', encoding="utf-8")       # shorter: rewritten from the start
    v.refresh()
    assert [r["epoch"] for r in v.rows] == [7]


def test_runview_refuses_a_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        RunView(tmp_path / "nope")


def test_state_is_told_from_the_run_s_own_files(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    _jl(d / "metrics.jsonl", [_epoch_row(0)])
    v = RunView(d, stale_after=60)
    assert v.state()[0] == "training"
    assert v.state(now=time.time() + 3600)[0] == "stalled"                          # silent for an hour, never "done"
    _jl(d / "control.jsonl", [{"action": "pause"}])
    v.refresh()
    assert v.state()[0] == "paused"
    _jl(d / "control.jsonl", [{"action": "resume"}])
    v.refresh()
    assert v.state()[0] == "training"
    _jl(d / "alarms.jsonl", [_alarm("divergence", "hard")])
    v.refresh()
    assert v.state()[0] == "stopped by alarm" and "divergence" in v.state()[1]
    d2 = tmp_path / "r2"
    d2.mkdir()
    (d2 / "status.json").write_text(json.dumps({"done": True, "epochs_completed": 3, "stopped_by_user": True}))
    assert RunView(d2).state()[0] == "stopped by user"
    (d2 / "status.json").write_text(json.dumps({"done": True, "epochs_completed": 3}))
    assert RunView(d2).state()[0] == "finished"


def test_horizons_and_labels_come_from_the_logs_and_config(full_run):
    v = RunView(full_run)
    assert v.horizons == H and v.total_epochs == 4
    assert T.horizon_label("h1", v.display_config) == "h1 (15 bars)"


def test_thresholds_fall_back_to_the_repository_file_when_the_recorded_path_is_gone(full_run):
    v = RunView(full_run)
    assert "gap_growth" in v.thresholds and "loss_spike" in v.thresholds


# ------------------------------------------------------------------------------- views on a full run
def _traces(fig):
    return [t for t in fig.data if getattr(t, "x", None) is not None and any(x is not None for x in t.x)]


@pytest.mark.parametrize("name", ["loss_figure", "gradient_figure", "saturation_figure", "distribution_figure",
                                  "baseline_figure", "alarm_figure"])
def test_every_view_draws_every_panel_on_a_full_run(full_run, name):
    v = RunView(full_run)
    fig = getattr(L, name)(v)
    assert T.empty_panels(fig) == []
    notes = [a.text for a in fig.layout.annotations if a.text and "not logged" in a.text]
    assert notes == [], notes


def test_horizon_colours_and_dotted_training_in_the_loss_figure(full_run):
    fig = L.loss_figure(RunView(full_run))
    by_name = {t.name: t for t in fig.data if t.name}
    for h in H:
        solid = next(t for t in fig.data if t.name and t.name.startswith(h) and "train" not in t.name)
        assert solid.line.color == T.HORIZON_COLORS[h] and solid.line.dash == T.VAL_DASH
    train = [t for t in fig.data if t.name and t.name.endswith(" train")]
    assert train and all(t.line.dash == T.TRAIN_DASH for t in train)
    assert by_name["validation loss"].line.dash == T.VAL_DASH
    assert by_name["train loss (epoch mean)"].line.dash == T.TRAIN_DASH


def test_non_horizon_series_never_use_a_horizon_colour(full_run):
    v = RunView(full_run)
    horizon = set(T.HORIZON_COLORS[h] for h in H)
    for fn in (L.gradient_figure,):
        fig = fn(v)
        for t in fig.data:
            col = getattr(getattr(t, "line", None), "color", None) or getattr(getattr(t, "marker", None), "color", None)
            if isinstance(col, str):
                assert col not in horizon, (t.name, col)


def test_step_window_losses_are_drawn_against_the_optimizer_step(full_run):
    fig = L.loss_figure(RunView(full_run))
    t = next(t for t in fig.data if t.name and t.name.startswith("window loss"))
    assert list(t.x)[:3] == [10, 20, 30] and len(t.x) == 16
    end = next(t for t in fig.data if t.name == "validation loss")
    assert list(end.x) == [40, 80, 120, 160], "epoch ends sit at the cumulative step"


def test_gradient_figure_shows_shares_when_the_probe_is_on_and_says_why_when_it_is_off(full_run, tmp_path):
    fig = L.gradient_figure(RunView(full_run))
    assert any(isinstance(t.name, str) and t.name == "point" and t.type == "bar" for t in fig.data)
    assert not any("PROBE_GRADIENTS" in (a.text or "") for a in fig.layout.annotations)
    d = tmp_path / "noprobe"
    d.mkdir()
    _jl(d / "metrics.jsonl", [_epoch_row(e) for e in range(3)])
    (d / "config.yaml").write_text("EPOCHS: 3\n")
    fig = L.gradient_figure(RunView(d))
    assert any("PROBE_GRADIENTS" in (a.text or "") for a in fig.layout.annotations)
    assert T.empty_panels(fig) == []


def test_loss_weights_that_moved_or_sit_at_the_clamp_get_a_legend_key(full_run):
    fig = L.gradient_figure(RunView(full_run))
    keyed = [t.name for t in fig.data if t.legend == "legend3" and t.showlegend]
    assert any(n.startswith("other weights") for n in keyed)       # pnl moved 0.1 -> 0.5 and sat at the clamp: one neutral group key
    assert not any(n.startswith("point") for n in keyed)           # constant 1.0: grey, named in the hover only


def test_distribution_figure_has_one_column_per_horizon_with_both_histograms(full_run):
    fig = L.distribution_figure(RunView(full_run))
    bars = [t for t in fig.data if t.type == "bar"]
    assert len(bars) == 2 * len(H)                                  # P(up) and sigma, latest epoch, per horizon
    assert abs(sum(bars[0].y) - 1.0) < 1e-9, "a histogram is drawn as shares"


def test_baseline_figure_draws_the_base_rate_and_noise_bands(full_run):
    fig = L.baseline_figure(RunView(full_run))
    assert any(t.name and t.name.endswith("base rate") for t in fig.data)
    assert len(fig.layout.shapes) >= 3 * len(H), "reference lines and noise bands"


def test_alarm_figure_lists_every_detector_and_the_hint_of_each_alarm(full_run):
    fig = L.alarm_figure(RunView(full_run))
    cats = list(next(t for t in fig.data if t.mode == "markers" and t.marker.size == 1).y)
    assert cats == list(RunView(full_run).thresholds), "one row per detector of the thresholds file"
    assert "loss_spike" in cats and "val_far_below_baseline" in cats
    table = next(t for t in fig.data if t.type == "table")
    flat = " ".join(str(x) for col in table.cells.values for x in col)
    assert "gap_growth" in flat and "overfitting" in flat and "early stopping" in flat
    skipped = next(t for t in fig.data if t.name and t.name.startswith("skipped"))
    assert list(skipped.y) == ["grad_share_low"]


def test_alarm_strip_html_is_green_when_clear_and_carries_the_hint_when_not(full_run, tmp_path):
    html = L.alarm_strip_html(RunView(full_run))
    assert "gap_growth" in html and "overfitting" in html and "early stopping" in html
    d = tmp_path / "clear"
    d.mkdir()
    (d / "monitor.json").write_text(json.dumps({"every_steps": 10}))
    assert "no alarm so far" in L.alarm_strip_html(RunView(d))
    _jl(d / "alarms.jsonl", [_alarm("divergence", "hard")])
    assert "divergence" in L.alarm_strip_html(RunView(d)) and T.CRITICAL in L.alarm_strip_html(RunView(d))


def test_status_html_names_the_state_and_the_counts(full_run):
    html = L.status_html(RunView(full_run))
    assert "finished" in html and "1 soft" in html


# ------------------------------------------------------------------------------- not logged, never empty
@pytest.fixture
def bare_run(tmp_path):
    d = tmp_path / "bare"
    d.mkdir()
    _jl(d / "metrics.jsonl", [{"epoch": e, "loss": 5.0 - e, "val_loss": 5.5 - e} for e in range(3)])
    return d


@pytest.mark.parametrize("name,reason", [("gradient_figure", "NT-037"), ("saturation_figure", "monitor"),
                                         ("distribution_figure", "probe.jsonl"), ("baseline_figure", "val_dir_loss_h"),
                                         ("alarm_figure", "monitor")])
def test_a_signal_the_run_does_not_log_is_shown_as_not_logged_with_the_reason(bare_run, name, reason):
    fig = getattr(L, name)(RunView(bare_run))
    text = " ".join(a.text for a in fig.layout.annotations if a.text)
    assert "not logged" in text and reason in text
    assert T.empty_panels(fig) == []


def test_the_loss_figure_on_a_run_with_only_a_total_still_notes_the_terms_it_lacks(bare_run):
    fig = L.loss_figure(RunView(bare_run))
    text = " ".join(a.text for a in fig.layout.annotations if a.text)
    assert "not logged" in text and T.empty_panels(fig) == []


def test_an_empty_run_directory_gives_not_logged_figures_not_errors(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    v = RunView(d)
    assert v.state()[0] == "idle"
    for fn in (L.loss_figure, L.gradient_figure, L.saturation_figure, L.distribution_figure, L.baseline_figure,
               L.alarm_figure):
        assert "not logged" in " ".join(a.text for a in fn(v).layout.annotations if a.text)
    assert "not logged" in L.alarm_strip_html(v)


# ------------------------------------------------------------------------------- the picker and the panel
def test_newest_notebook_run_prefers_a_notebook_tagged_run_and_sees_runs_without_a_bundle(tmp_path):
    runs = tmp_path / "runs"
    old, new, other = runs / "a_old", runs / "b_new", runs / "c_other"
    for d in (old, new, other):
        d.mkdir(parents=True)
        _jl(d / "metrics.jsonl", [{"epoch": 0}])
    (old / "meta.json").write_text(json.dumps({"tags": ["notebook"]}))
    (new / "meta.json").write_text(json.dumps({"tags": ["notebook"]}))
    (other / "meta.json").write_text(json.dumps({"tags": ["sweep"]}))
    now = time.time()
    os.utime(old / "metrics.jsonl", (now - 300, now - 300))
    os.utime(new / "metrics.jsonl", (now - 100, now - 100))
    os.utime(other / "metrics.jsonl", (now, now))
    assert newest_notebook_run(runs) == new                         # not "other": it is not a notebook run
    assert not (new / "artifacts" / "weights.h5").exists()          # and it needs no serving bundle (still training)
    with pytest.raises(FileNotFoundError):
        newest_notebook_run(tmp_path / "nothing")


def test_find_runs_can_leave_out_engine_cells(tmp_path):
    runs = tmp_path / "runs"
    (runs / "scenarios" / "s" / "cell").mkdir(parents=True)
    (runs / "scenarios" / "s" / "cell" / "metrics.jsonl").write_text("{}\n")
    (runs / "plain").mkdir()
    (runs / "plain" / "metrics.jsonl").write_text("{}\n")
    assert [p.name for p in find_runs(runs, include_engine=False)] == ["plain"]
    assert {p.name for p in find_runs(runs)} == {"plain", "cell"}


def test_panel_widget_has_a_tab_per_view_and_redraws_what_the_run_appends(full_run):
    pytest.importorskip("ipywidgets")
    panel = LivePanel.attach(full_run)
    box = panel.widget()
    assert list(box.children[3].titles) == list(VIEWS)
    assert "finished" in panel._w["header"].value and "gap_growth" in panel._w["strip"].value
    first = panel._w["outs"]["Alarms"].outputs
    assert first and "plotly" in json.dumps(first[0]["data"])      # the open tab was drawn
    panel._w["tab"].selected_index = 1
    assert panel._w["outs"]["Losses"].outputs                        # a tab draws when it is opened
    _jl(full_run / "alarms.jsonl", [_alarm("loss_spike", "soft", 150, 3)])
    assert panel.refresh()
    panel._redraw()
    assert "loss_spike" in panel._w["strip"].value


def test_panel_without_a_session_says_the_controls_are_for_runs_started_here(full_run):
    pytest.importorskip("ipywidgets")
    panel = LivePanel.attach(full_run)
    panel.widget()
    panel.pause()
    panel.stop()                                                      # no session: nothing to control, nothing raised
    assert "LivePanel.launch" in panel._w["box"].children[1].value


def test_watch_redraws_in_its_own_thread_and_ends_when_the_run_is_done(tmp_path):
    pytest.importorskip("ipywidgets")
    d = tmp_path / "live"
    d.mkdir()
    _jl(d / "metrics.jsonl", [_epoch_row(0)])
    panel = LivePanel.attach(d, refresh_seconds=0.1)
    panel.widget()
    panel.watch()
    _jl(d / "metrics.jsonl", [_epoch_row(1)])
    deadline = time.time() + 10
    while len(panel.view.rows) < 2 and time.time() < deadline:
        time.sleep(0.05)
    assert len(panel.view.rows) == 2
    (d / "status.json").write_text(json.dumps({"done": True, "epochs_completed": 2}))
    t = panel._thread
    t.join(timeout=10)
    assert not t.is_alive(), "the poller stops by itself once the run is done"
    assert "finished" in panel._w["header"].value


# ------------------------------------------------------------------------------- the repository's stored runs
def _stored_runs():
    notebook_runs = sorted((REPO / "runs").glob("2026120*-*/metrics.jsonl"))
    engine = sorted((REPO / "runs" / "experiments" / "nt323_speed").glob("*/metrics.jsonl"))
    return notebook_runs, engine


@pytest.mark.parametrize("which", [0, 1], ids=["notebook_run", "engine_cell"])
def test_the_panel_opens_on_a_stored_finished_run(which):
    nb, eng = _stored_runs()
    cands = (nb, eng)[which]
    if not cands:
        pytest.skip("the stored run is not in this checkout")
    d = cands[-1].parent
    panel = LivePanel.attach(d)
    assert panel.view.state()[0] == "finished" and len(panel.view.rows) >= 1
    for title, fig in panel.figures().items():
        assert T.empty_panels(fig) == [], title
    assert panel.view.horizons == H


def test_the_default_is_the_newest_notebook_run_of_the_repository():
    runs = REPO / "runs"
    if not list(runs.glob("2026120*-*/metrics.jsonl")):
        pytest.skip("no stored notebook run")
    d = newest_notebook_run(runs)
    assert json.loads((d / "meta.json").read_text())["tags"] == ["notebook"]
    assert np.isfinite(RunView(d).rows[-1]["loss"])


# ------------------------------------------------------------------------------- the notebook-01 session
def _session(tmp_path):
    from types import SimpleNamespace

    from neural_trade.core.config import Config
    from neural_trade.notebook import TrainingSession

    d = tmp_path / "run"
    d.mkdir()
    return TrainingSession(Config(EPOCHS=1), run_context=SimpleNamespace(run_dir=d)), d


def test_session_buttons_append_to_control_jsonl_once_per_press(tmp_path):
    s, d = _session(tmp_path)
    s.status = "training"
    s.pause()
    s.resume()
    s.stop()
    s.stop()                                                  # a second press records nothing new
    acts = [json.loads(ln)["action"] for ln in (d / "control.jsonl").read_text().splitlines()]
    assert acts == ["pause", "resume", "stop"] and s.stopped_by_user
    assert RunView(d).state()[0] == "stopping"


def test_session_stop_marks_the_status_json_only_when_the_user_stopped(tmp_path):
    s, d = _session(tmp_path)
    (d / "status.json").write_text(json.dumps({"done": True, "epochs_completed": 2}))
    s._record_stop_in_status()                                # not stopped: untouched
    assert "stopped_by_user" not in json.loads((d / "status.json").read_text())
    s.history = [{}, {}]
    s.status = "training"
    s.stop()
    s._record_stop_in_status()                                # pressed, but no batch applied it yet: untouched (NT-342)
    assert "stopped_by_user" not in json.loads((d / "status.json").read_text())
    s._stopped_early = True                                   # the Keras callback applied it before the last batch
    s._record_stop_in_status()
    st = json.loads((d / "status.json").read_text())
    assert st["stopped_by_user"] is True and st["stopped_after_epochs"] == 2 and st["done"] is True


def test_session_without_a_run_directory_records_nothing_and_does_not_fail():
    from neural_trade.core.config import Config
    from neural_trade.notebook import TrainingSession

    s = TrainingSession(Config(EPOCHS=1))
    s.status = "training"
    s.pause()
    s.resume()
    s.stop()
    s._record_stop_in_status()


def test_notebook_01_widget_shows_the_alarm_strip_from_the_run_directory(tmp_path):
    pytest.importorskip("ipywidgets")
    s, d = _session(tmp_path)
    _jl(d / "monitor.json", [{"every_steps": 10}])
    w = s.widget()
    assert s._w["alarms"] in w.children
    s._update_alarm_strip()
    assert "no alarm so far" in s._w["alarms"].value
    _jl(d / "alarms.jsonl", [_alarm("loss_spike", "soft", 50, 1)])
    s._update_alarm_strip()
    assert "loss_spike" in s._w["alarms"].value and "overfitting" in s._w["alarms"].value
