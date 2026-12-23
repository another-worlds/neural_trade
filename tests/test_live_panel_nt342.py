# ruff: noqa: F811
"""NT-342 (follow-ups of NT-328's re-QA): a Stop during the evaluation, the alarm-stop state, stalled from paused or
stopping, the picker and runs/impl_logs, and four figure fixes (the 'other terms' colour, the collapse zone's severity
colour, the clipped-share label, the gru_saturation threshold's label)."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from neural_trade.notebook.live_panel import LivePanel, newest_notebook_run
from neural_trade.telemetry.run_view import RunView
from neural_trade.visualization import live_training as L
from neural_trade.visualization import theme as T
from neural_trade.visualization.live_training import TERM_COLOR

from tests.test_live_panel import _alarm, _epoch_row, _jl, _probe_row, full_run  # noqa: F401


def _acts(d):
    p = d / "control.jsonl"
    return [json.loads(x)["action"] for x in p.read_text().splitlines()] if p.exists() else []


# ---------------------------------------------------------------------- 1. a Stop during the evaluation
def _fake_training(monkeypatch, *, stop_at=None, stop_after_fit=False, stop_before_train_end=False):
    """Replace train_and_evaluate by a loop that drives the session's Keras callback as Keras would, writing
    status.json ``done`` at the end of fit (as the epoch logger does), then 'evaluating' for a moment."""
    import neural_trade.serving.indicator_report as IR
    import neural_trade.training.trainer as TR

    holder = {}

    def fake(*, config, run_context, epochs, extra_callbacks, **kw):
        cb = extra_callbacks[0]
        session = holder["session"]
        model = SimpleNamespace(stop_training=False)
        cb.set_model(model)
        steps = 4
        cb.set_params({"steps": steps, "epochs": epochs})
        cb.on_train_begin()
        done = 0
        for e in range(epochs):
            cb.on_epoch_begin(e)
            for b in range(steps):
                if stop_at == (e, b):
                    session.stop()
                cb.on_train_batch_end(b, {"loss": 1.0})
                if model.stop_training:
                    break
            if stop_before_train_end and e == epochs - 1:
                session.stop()                   # pressed in the last epoch's validation: no batch ends after it
            cb.on_epoch_end(e, {"loss": 1.0, "val_loss": 1.0})
            done = e + 1
            if model.stop_training:
                break
        (run_context.run_dir / "status.json").write_text(json.dumps({"done": True, "epochs_completed": done}))
        cb.on_train_end()
        if stop_after_fit:
            session.stop()                       # pressed while the evaluation runs
        time.sleep(holder.get("eval_seconds", 0.0))
        return SimpleNamespace(weights_epoch=done)

    monkeypatch.setattr(TR, "train_and_evaluate", fake)
    monkeypatch.setattr(IR, "write_indicator_report", lambda *a, **k: None)
    return holder


def _launched(tmp_path, holder, epochs=3):
    from neural_trade.core.config import Config
    from neural_trade.notebook import TrainingSession

    d = tmp_path / "run"
    d.mkdir()
    cfg = Config(EPOCHS=epochs)
    s = TrainingSession(cfg, run_context=SimpleNamespace(run_dir=d, config=cfg.copy()), epochs=epochs)
    holder["session"] = s
    return s, d


def test_a_stop_after_fit_does_not_call_the_run_stopped_early(tmp_path, monkeypatch):
    holder = _fake_training(monkeypatch, stop_after_fit=True)
    s, d = _launched(tmp_path, holder)
    s.start()
    s.wait(timeout=60)
    st = json.loads((d / "status.json").read_text())
    assert "stopped_by_user" not in st, "every epoch trained: the run was not stopped early"
    assert "stop" not in _acts(d) and "stopped" not in _acts(d)
    assert "stop_after_fit" in _acts(d), "the press is recorded, as a press after the training"
    assert s.status == "finished"
    assert RunView(d).state()[0] == "finished"


def test_a_stop_in_the_last_validation_that_no_batch_honoured_is_not_a_stop(tmp_path, monkeypatch):
    holder = _fake_training(monkeypatch, stop_before_train_end=True)
    s, d = _launched(tmp_path, holder)
    s.start()
    s.wait(timeout=60)
    assert "stopped_by_user" not in json.loads((d / "status.json").read_text())
    assert _acts(d) == ["stop", "stop_unused"]
    assert s.status == "finished" and RunView(d).state()[0] == "finished"


def test_a_stop_during_training_still_stops_the_run_early(tmp_path, monkeypatch):
    holder = _fake_training(monkeypatch, stop_at=(1, 1))
    s, d = _launched(tmp_path, holder)
    s.start()
    s.wait(timeout=60)
    st = json.loads((d / "status.json").read_text())
    assert st["stopped_by_user"] is True and st["stopped_after_epochs"] == 2
    assert _acts(d) == ["stop", "stopped"]
    assert s.status == "stopped early - evaluated" and RunView(d).state()[0] == "stopped by user"


def test_a_stop_on_the_very_last_batch_is_not_a_stop_either(tmp_path, monkeypatch):
    holder = _fake_training(monkeypatch, stop_at=(2, 3))         # epochs=3, steps=4: the last batch of the last epoch
    s, d = _launched(tmp_path, holder)
    s.start()
    s.wait(timeout=60)
    assert "stopped_by_user" not in json.loads((d / "status.json").read_text())
    assert _acts(d) == ["stop", "stop_unused"] and RunView(d).state()[0] == "finished"


def test_the_panel_of_a_launched_run_keeps_polling_through_the_evaluation_and_shows_the_final_state(tmp_path):
    pytest.importorskip("ipywidgets")
    d = tmp_path / "eval"
    d.mkdir()
    _jl(d / "metrics.jsonl", [_epoch_row(0)])
    (d / "status.json").write_text(json.dumps({"done": True, "epochs_completed": 1}))   # fit ended
    session = SimpleNamespace(running=True, error=None)
    panel = LivePanel(d, session=session, refresh_seconds=0.05)
    panel.widget()
    panel.watch()
    time.sleep(0.5)
    assert panel._thread.is_alive(), "status.json says done, but the launched run is still evaluating"
    assert "evaluating" in panel._w["header"].value and "finished" not in panel._w["header"].value
    # the run ends: a Stop pressed during the evaluation shows the run's own final state
    _jl(d / "control.jsonl", [{"action": "stop_after_fit"}])
    session.running = False
    panel._thread.join(timeout=10)
    assert not panel._thread.is_alive()
    assert "finished" in panel._w["header"].value and "evaluating" not in panel._w["header"].value


def test_an_attached_run_whose_status_says_done_is_finished_without_a_session(full_run):
    assert LivePanel.attach(full_run).state()[0] == "finished"


# ---------------------------------------------------------------------- 2. a hard-alarm stop of a launched run
def test_a_launched_run_stopped_by_a_hard_alarm_reads_stopped_by_alarm(tmp_path):
    d = tmp_path / "hard"
    d.mkdir()
    _jl(d / "metrics.jsonl", [_epoch_row(0)])
    _jl(d / "alarms.jsonl", [_alarm("divergence", "hard", 81, 1)])
    _jl(d / "control.jsonl", [{"action": "failed", "error": "HardAlarmError: hard alarm 'divergence' at step 81"}])
    state, text = RunView(d).state()
    assert state == "stopped by alarm" and "divergence" in text and "81" in text


def test_a_launched_run_that_failed_for_another_reason_after_a_hard_alarm_still_reads_failed(tmp_path):
    d = tmp_path / "other"
    d.mkdir()
    _jl(d / "alarms.jsonl", [_alarm("divergence", "hard", 81, 1)])
    _jl(d / "control.jsonl", [{"action": "failed", "error": "OSError: disk full"}])
    assert RunView(d).state()[0] == "failed"


# ---------------------------------------------------------------------- 3. stalled from paused or stopping
@pytest.mark.parametrize("acts,live", [(["pause"], "paused"), (["stop"], "stopping"), (["pause", "stop"], "stopping")])
def test_a_run_that_stopped_writing_while_paused_or_stopping_reaches_stalled(tmp_path, acts, live):
    d = tmp_path / "r"
    d.mkdir()
    _jl(d / "metrics.jsonl", [_epoch_row(0)])
    _jl(d / "control.jsonl", [{"action": a} for a in acts])
    v = RunView(d, stale_after=60)
    assert v.state()[0] == live
    state, text = v.state(now=time.time() + 3600)
    assert state == "stalled" and live in text


def test_an_attached_panel_on_a_run_paused_for_ever_ends(tmp_path):
    pytest.importorskip("ipywidgets")
    import os

    d = tmp_path / "p"
    d.mkdir()
    _jl(d / "metrics.jsonl", [_epoch_row(0)])
    _jl(d / "control.jsonl", [{"action": "pause"}])
    old = time.time() - 3600
    for n in ("metrics.jsonl", "control.jsonl"):
        os.utime(d / n, (old, old))
    panel = LivePanel.attach(d, refresh_seconds=0.05, stale_after=60)
    panel.widget()
    panel.watch()
    panel._thread.join(timeout=10)
    assert not panel._thread.is_alive() and "stalled" in panel._w["header"].value


def test_a_launched_run_paused_for_long_is_paused_not_stalled(tmp_path):
    import os

    d = tmp_path / "p"
    d.mkdir()
    _jl(d / "control.jsonl", [{"action": "pause"}])
    old = time.time() - 3600
    os.utime(d / "control.jsonl", (old, old))
    panel = LivePanel(d, session=SimpleNamespace(running=True, error=None), stale_after=60)
    assert panel.state()[0] == "paused"


# ---------------------------------------------------------------------- 7. the picker and runs/impl_logs
def test_newest_notebook_run_ignores_runs_impl_logs(tmp_path):
    import os

    runs = tmp_path / "runs"
    real, log = runs / "20261202T000000Z-real", runs / "impl_logs" / "nt-999" / "copy"
    for d in (real, log):
        d.mkdir(parents=True)
        _jl(d / "metrics.jsonl", [{"epoch": 0}])
        (d / "meta.json").write_text(json.dumps({"tags": ["notebook"]}))
    now = time.time()
    os.utime(real / "metrics.jsonl", (now - 300, now - 300))
    assert newest_notebook_run(runs) == real
    (real / "meta.json").write_text(json.dumps({"tags": ["sweep"]}))      # the fallback ignores it too
    assert newest_notebook_run(runs) == real


# ---------------------------------------------------------------------- 4. 'other terms' against its neighbours
def _lab(hexcol):
    h = hexcol.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    r, g, b = [((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in rgb]
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116      # noqa: E731
    return np.array([116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))])


def _de76(a, b):
    return float(np.linalg.norm(_lab(a) - _lab(b)))


def test_cie76_reference_values():
    assert _de76("#9a9890", "#8a8984") == pytest.approx(6.0, abs=0.1)        # the QA finding, recomputed
    assert _de76("#000000", "#ffffff") == pytest.approx(100.0, abs=0.01)


def test_other_terms_is_distinguishable_from_every_term_in_the_stacked_share_bars(tmp_path):
    from tests.test_live_panel_repair import _wide_run

    v = RunView(_wide_run(tmp_path, "wide"))
    fig = L.gradient_figure(v)
    bars = [t for t in fig.data if t.type == "bar"]
    cols = {t.name: t.marker.color for t in bars}
    other = cols["other terms"]
    assert other == L.OTHER_TERMS_COLOR
    for name, col in cols.items():
        if name != "other terms":
            assert _de76(other, col) >= 15, (name, col, _de76(other, col))
    for name in L._CORE_TERMS:                                  # every term that can stand next to it in a stack
        assert _de76(other, TERM_COLOR[name]) >= 15, name
    assert _de76(other, T.PAPER) >= 15 and _de76(other, T.SURFACE) >= 15     # and visible on the panel
    assert other not in [T.horizon_color(f"h{i}") for i in range(3)] + [T.GOOD, T.WARNING, T.SERIOUS, T.CRITICAL]


# ---------------------------------------------------------------------- 5. the collapse zone's colour is its severity's
def _with_thresholds(d, tmp_path, **sev):
    import yaml

    from neural_trade.telemetry.run_view import THRESHOLDS_FILE

    doc = yaml.safe_load(THRESHOLDS_FILE.read_text(encoding="utf-8"))
    for name, s in sev.items():
        doc["detectors"][name]["severity"] = s
    p = tmp_path / "thr.yaml"
    p.write_text(yaml.safe_dump(doc), encoding="utf-8")
    (d / "monitor.json").write_text(json.dumps({"thresholds_path": str(p)}))


def test_the_collapse_zone_of_a_soft_detector_is_amber_and_of_a_hard_one_red(full_run, tmp_path):
    def zones(v):
        return [sh.fillcolor for sh in L.saturation_figure(v).layout.shapes if sh.type == "rect"]

    v = RunView(full_run)
    assert v.thresholds["p_up_collapsed"]["severity"] == "soft"
    assert zones(v) == [T.WARNING, T.WARNING], "soft is amber, as in the alarm figure"
    _with_thresholds(full_run, tmp_path, p_up_collapsed="hard")
    assert zones(RunView(full_run)) == [T.CRITICAL, T.CRITICAL]


# ---------------------------------------------------------------------- 6. the clipped-share label is not crossed
def _label_box_hits(fig, ann, xs, ys, panel_w_frac=L._LABEL_FRAC, h=L._LABEL_H):
    """How many points of the polylines (xs, ys) fall in the label's box (x as a share of the panel, y in data units)."""
    lo, hi = float(min(xs[0])), float(max(xs[0]))
    hits = 0
    for x, y in zip(xs, ys):
        fx = np.linspace(x[0], x[-1], 400)
        fy = np.interp(fx, x, y)
        u = (fx - lo) / (hi - lo)
        inx = (u >= 1 - panel_w_frac) if ann.xanchor == "right" else (u <= panel_w_frac)
        iny = (fy >= ann.y) & (fy <= ann.y + h) if ann.yanchor == "bottom" else (fy <= ann.y) & (fy >= ann.y - h)
        hits += int(np.sum(inx & iny))
    return hits


#: a monitor.json that records v1's file: since NT-366 a run that recorded no file shows no threshold lines
V1_RECORD = {"thresholds_file": "configs/monitor_thresholds_v1.yaml", "every_steps": 10}


def test_the_clipped_share_label_is_not_crossed_by_the_lines(tmp_path):
    d = tmp_path / "clip"
    d.mkdir()
    rising = [0.0, 0.0, 0.02, 0.02, 0.05, 0.07, 0.1, 0.13, 0.19, 0.27, 0.26, 0.35]      # QA's run: crosses on the right
    rows = []
    for e, c in enumerate(rising):
        r = _epoch_row(e)
        r.update(n_steps=100, grad_clip_steps_main=c * 100, grad_clip_steps_indicator=max(c - 0.03, 0) * 100)
        rows.append(r)
    _jl(d / "metrics.jsonl", rows)
    (d / "config.yaml").write_text("EPOCHS: 12\nHORIZON_STEPS: [10, 15, 20]\n")
    (d / "monitor.json").write_text(json.dumps(V1_RECORD))     # the file the lines come from (NT-366: none, no lines)
    fig = L.gradient_figure(RunView(d))
    ann = next(a for a in fig.layout.annotations if a.text and "above 0.25" in a.text)
    tr = [t for t in fig.data if t.name and t.name.startswith("clipped,")]
    xs, ys = [np.asarray(t.x, float) for t in tr], [np.asarray(t.y, float) for t in tr]
    assert _label_box_hits(fig, ann, xs, ys) == 0
    # and on a run whose lines rise on the left, the label goes right
    d2 = tmp_path / "clip2"
    d2.mkdir()
    rows = []
    for e, c in enumerate(rising[::-1]):
        r = _epoch_row(e)
        r.update(n_steps=100, grad_clip_steps_main=c * 100, grad_clip_steps_indicator=c * 100)
        rows.append(r)
    _jl(d2 / "metrics.jsonl", rows)
    (d2 / "config.yaml").write_text("EPOCHS: 12\nHORIZON_STEPS: [10, 15, 20]\n")
    (d2 / "monitor.json").write_text(json.dumps(V1_RECORD))
    fig = L.gradient_figure(RunView(d2))
    ann = next(a for a in fig.layout.annotations if a.text and "above 0.25" in a.text)
    tr = [t for t in fig.data if t.name and t.name.startswith("clipped,")]
    assert _label_box_hits(fig, ann, [np.asarray(t.x, float) for t in tr], [np.asarray(t.y, float) for t in tr]) == 0


# ---------------------------------------------------------------------- 8. the gru_saturation threshold says what it reads
def test_the_gru_saturation_threshold_names_the_series_the_detector_reads(full_run):
    fig = L.saturation_figure(RunView(full_run))
    texts = [a.text for a in fig.layout.annotations if a.text and "0.9" in a.text]
    assert texts and all("share of |h| > bound" in t for t in texts), texts
    assert fig.layout.annotations[0].text == "Bi-GRU output saturation (the monitor reads the share line only)"
    lab = next(a for a in fig.layout.annotations if a.text and "0.9" in a.text)
    assert lab.bgcolor, "the |h| quantile lines may pass under the label: it keeps a backdrop to stay readable"
