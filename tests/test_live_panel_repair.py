# ruff: noqa: F811
"""NT-328 repair round 1 (qa-deep): the figures' colour rules, the thresholds' wording, final states of the poller and the
monitor's two files under non-finite values, an empty probe batch and failing writes."""
from __future__ import annotations

import json
import logging
import os
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from neural_trade.notebook.live_panel import LivePanel
from neural_trade.telemetry.run_view import RunView
from neural_trade.visualization import live_training as L
from neural_trade.visualization import theme as T
from neural_trade.visualization.live_training import TERM_COLOR

from tests.test_live_panel import _alarm, _epoch_row, _jl, _probe_row, _session, full_run  # noqa: F401


def _panels(fig):
    """{x axis: [(trace name, colour)]} of the drawn traces that have a colour."""
    out = {}
    for t in fig.data:
        col = getattr(getattr(t, "line", None), "color", None) or getattr(getattr(t, "marker", None), "color", None)
        if isinstance(col, str) and t.x is not None and any(x is not None for x in t.x):
            out.setdefault(t.xaxis or "x", []).append((t.name, col))
    return out


def _wide_run(tmp_path, name, **extra):
    d = tmp_path / name
    d.mkdir()
    rows = [_epoch_row(e, probe_grad=True) for e in range(4)]
    for r in rows:
        for i, t in enumerate(("t_perp", "casimir", "hd", "ife", "vac", "vac_overflow")):
            r[f"val_{t}_loss"] = 10.0 ** (-i) * (1 + r["epoch"])
        r["val_reg_loss"], r["val_inter_reg"] = 0.5, 0.01
        r.update(extra)
    _jl(d / "metrics.jsonl", rows)
    (d / "config.yaml").write_text("EPOCHS: 4\nHORIZON_STEPS: [10, 15, 20]\n")
    return d


# ---------------------------------------------------------------------- 1. one colour per loss term
def test_every_loss_term_keeps_one_colour_and_no_panel_repeats_one(tmp_path):
    fig = L.loss_figure(RunView(_wide_run(tmp_path, "wide")))
    for ts in _panels(fig).values():
        for name, col in ts:
            if name in TERM_COLOR:
                assert col == TERM_COLOR[name], name
    for ax, ts in _panels(fig).items():
        cols = [c for n, c in ts if n in TERM_COLOR]
        assert len(cols) == len(set(cols)), (ax, ts)
    phys = [t for ts in _panels(fig).values() for t in ts if t[0] in L._PHYSICS_TERMS]
    assert len(phys) == len(L._PHYSICS_TERMS), "all six physics terms are drawn, in one panel"
    assert len(set(TERM_COLOR[t] for t in L._PHYSICS_TERMS)) == len(L._PHYSICS_TERMS)
    assert max(len(g) for g in (L._CORE_TERMS, L._PHYSICS_TERMS, L._REG_TERMS)) <= len(T.OTHER_SERIES)


def test_a_term_keeps_its_colour_when_the_magnitude_order_changes(tmp_path):
    a = _wide_run(tmp_path, "a")
    b = _wide_run(tmp_path, "b")
    rows = [json.loads(ln) for ln in (b / "metrics.jsonl").read_text().splitlines()]
    for r in rows:                                # swap the magnitudes: t_perp becomes the smallest, vac_overflow the largest
        r["val_t_perp_loss"], r["val_vac_overflow_loss"] = r["val_vac_overflow_loss"], r["val_t_perp_loss"]
    (b / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ca = {n: c for ts in _panels(L.loss_figure(RunView(a))).values() for n, c in ts if n in TERM_COLOR}
    cb = {n: c for ts in _panels(L.loss_figure(RunView(b))).values() for n, c in ts if n in TERM_COLOR}
    assert ca == cb and ca["t_perp"] == TERM_COLOR["t_perp"]


def test_terms_with_zero_values_are_named_in_their_panel_title(full_run):
    fig = L.loss_figure(RunView(full_run))
    texts = [x.text or "" for x in fig.layout.annotations]
    assert any("physics terms" in t and "exactly 0 or absent" in t and "ife" in t and "t_perp" not in t for t in texts)


def test_gradient_bars_use_the_fixed_term_colours(full_run):
    fig = L.gradient_figure(RunView(full_run))
    bars = [t for t in fig.data if t.type == "bar"]
    assert bars and all(t.marker.color == TERM_COLOR.get(t.name, L.OTHER_TERMS_COLOR) for t in bars)


# ---------------------------------------------------------------------- 2, 3, 5, 6, 7
def test_non_finite_steps_is_not_a_status_coloured_series(full_run, tmp_path):
    fig = L.saturation_figure(RunView(full_run))
    assert next(t for t in fig.data if t.name == "non-finite steps").line.color != T.CRITICAL
    d = tmp_path / "nf"
    d.mkdir()
    rows = [_epoch_row(e) for e in range(3)]
    rows[1]["nonfinite_grad_steps"] = 4.0
    _jl(d / "metrics.jsonl", rows)
    mk = next(t for t in L.saturation_figure(RunView(d)).data if t.name == "epoch with non-finite steps")
    assert mk.marker.symbol == "x" and mk.marker.color == T.CRITICAL and list(mk.x) == [2.0] and list(mk.y) == [4.0]


def test_no_dotted_line_means_anything_but_training_in_the_baseline_figure(full_run):
    fig = L.baseline_figure(RunView(full_run))
    assert not [sh for sh in fig.layout.shapes if sh.line.dash in ("dot", "dashdot")]
    assert not [t for t in fig.data if t.line.dash in ("dot", "dashdot")]


def test_threshold_labels_follow_the_severity_in_the_thresholds_file(full_run):
    v = RunView(full_run)
    text = " ".join(a.text or "" for a in L.saturation_figure(v).layout.annotations)
    assert v.thresholds["gru_saturation"]["severity"] == "soft"
    assert "share of |h| > bound: soft alarm above 0.9" in text and "monitor: soft alarm below" in text
    assert "stops the run" not in text
    v._thresholds = {**v.thresholds, "gru_saturation": {"threshold": 0.8, "severity": "hard", "op": "gt"}}
    assert "share of |h| > bound: stops the run above 0.8" in " ".join(a.text or "" for a in L.saturation_figure(v).layout.annotations)
    v._thresholds = {}
    assert "above" not in " ".join(a.text or "" for a in L.saturation_figure(v).layout.annotations)
    # the same for the clipped-share line of the gradient figure
    v2 = RunView(full_run)
    assert "monitor: soft alarm above 0.25" in " ".join(a.text or "" for a in L.gradient_figure(v2).layout.annotations)


def test_collapse_zones_are_drawn_from_the_detector_threshold(full_run):
    v = RunView(full_run)
    thr = v.thresholds["p_up_collapsed"]["threshold"]
    zones = sorted((sh.y0, sh.y1) for sh in L.saturation_figure(v).layout.shapes
                   if sh.type == "rect" and sh.fillcolor == T.WARNING)      # soft: amber (NT-342)
    assert thr == 0.02 and zones == [(0.0, thr), (1.0 - thr, 1.0)]
    v._thresholds = {}
    assert not [sh for sh in L.saturation_figure(v).layout.shapes if sh.type == "rect"]


def test_status_html_is_neutral_unless_the_outcome_is_bad(tmp_path):
    d = tmp_path / "live"
    d.mkdir()
    _jl(d / "metrics.jsonl", [_epoch_row(0)])
    html = L.status_html(RunView(d))
    assert "training" in html and T.GOOD not in html and T.CRITICAL not in html
    _jl(d / "alarms.jsonl", [_alarm("divergence", "hard")])
    html = L.status_html(RunView(d))
    assert T.CRITICAL in html and "&#10006;" in html


def test_epoch_axes_show_whole_epochs_on_a_short_run(full_run):
    v = RunView(full_run)
    for fn in (L.loss_figure, L.gradient_figure, L.saturation_figure, L.baseline_figure, L.distribution_figure):
        axes = [ax for name, ax in fig_axes(fn(v)) if ax.get("dtick") == 1]
        assert axes and all(ax["tickformat"] == "d" for ax in axes), fn.__name__


def fig_axes(fig):
    return [(k, v) for k, v in fig.layout.to_plotly_json().items() if k.startswith("xaxis")]


# ---------------------------------------------------------------------- 8, 12. final states and the poller
def test_a_failed_run_is_a_final_state_with_its_error_and_the_poller_ends(tmp_path):
    pytest.importorskip("ipywidgets")
    d = tmp_path / "crash"
    d.mkdir()
    _jl(d / "metrics.jsonl", [_epoch_row(0)])
    _jl(d / "control.jsonl", [{"action": "failed", "error": "RuntimeError: boom"}])
    v = RunView(d)
    assert v.state()[0] == "failed" and "boom" in v.state()[1]
    assert "&#10006; failed" in L.status_html(v)
    panel = LivePanel.attach(d, refresh_seconds=0.1)
    panel.widget()
    panel.watch()
    panel._thread.join(timeout=10)
    assert not panel._thread.is_alive()


def test_an_attached_run_that_stopped_writing_is_stalled_and_the_poller_ends(tmp_path):
    pytest.importorskip("ipywidgets")
    d = tmp_path / "old"
    d.mkdir()
    _jl(d / "metrics.jsonl", [_epoch_row(0)])
    old = time.time() - 3600
    os.utime(d / "metrics.jsonl", (old, old))
    panel = LivePanel.attach(d, refresh_seconds=0.1, stale_after=60)
    state, text = panel.view.state()
    assert state == "stalled" and "60" in text or "1" in text
    assert RunView(d).stale_after == 300.0, "the documented default is 5 minutes"
    panel.widget()
    panel.watch()
    panel._thread.join(timeout=10)
    assert not panel._thread.is_alive()


def test_a_launched_run_whose_thread_is_alive_is_never_stalled(tmp_path):
    pytest.importorskip("ipywidgets")
    d = tmp_path / "long"
    d.mkdir()
    _jl(d / "metrics.jsonl", [_epoch_row(0)])
    old = time.time() - 3600
    os.utime(d / "metrics.jsonl", (old, old))
    panel = LivePanel(d, session=SimpleNamespace(running=True, error=None), refresh_seconds=0.1, stale_after=60)
    panel.widget()
    panel.watch()
    time.sleep(0.6)
    assert panel._thread.is_alive()
    panel.unwatch()


def test_stop_stays_stopping_until_the_stopped_record_even_when_done_is_written(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    _jl(d / "control.jsonl", [{"action": "stop"}])
    (d / "status.json").write_text(json.dumps({"done": True, "epochs_completed": 2}))
    v = RunView(d)
    assert v.state()[0] == "stopping"
    _jl(d / "control.jsonl", [{"action": "stopped"}])
    v.refresh()
    assert v.state()[0] == "stopped by user"


def test_a_session_records_its_failure_and_a_late_stop_records_nothing(tmp_path):
    s, d = _session(tmp_path)
    s.status = "finished"
    s.stop()
    assert not (d / "control.jsonl").exists(), "Stop on a run that is over would leave 'stopping' for ever"
    s._record_control("failed", error="RuntimeError: boom")
    assert RunView(d).state()[0] == "failed"


# ---------------------------------------------------------------------- 9, 10, 11. the monitor's files
def _monitor(tmp_path):
    from neural_trade.training.monitor import TrainingMonitor

    d = tmp_path / "mon"
    d.mkdir(exist_ok=True)
    return TrainingMonitor(d), d


def test_a_non_finite_probe_statistic_keeps_its_line_as_null_and_the_panel_shows_a_gap(tmp_path):
    from neural_trade.training.monitor import PROBE_FILE

    m, d = _monitor(tmp_path)
    row = _probe_row(0)
    row["stats"]["probe/p_up_std_h0"] = float("nan")
    row["p_up_q"]["h0"] = [float("nan")] * 3
    m._append(PROBE_FILE, row)
    m._append(PROBE_FILE, _probe_row(1))
    first = json.loads((d / PROBE_FILE).read_text().splitlines()[0])
    assert first["stats"]["probe/p_up_std_h0"] is None and "stats/probe/p_up_std_h0" in first["nonfinite"]
    assert m.n_write_errors == 0
    (d / "metrics.jsonl").write_text("".join(json.dumps(_epoch_row(e)) + "\n" for e in range(2)))
    v = RunView(d)
    assert len(v.probe) == 2
    x, y = L._probe_series(v, "probe/p_up_std_h0")
    assert list(x) == [1.0, 2.0] and np.isnan(y[0]) and y[1] == 0.08
    for fn in (L.saturation_figure, L.distribution_figure):
        assert T.empty_panels(fn(v)) == []


def test_an_empty_probe_batch_leaves_the_detector_inputs_as_before_the_histograms(tmp_path):
    m, _ = _monitor(tmp_path)
    empty, n_h = np.zeros((0, 1), dtype="float32"), 3
    outs = [empty] * (1 + 3 * n_h) + [np.zeros((0, 4), dtype="float32")]
    m._probe_model = lambda x: outs
    m._gru_index = 1 + 3 * n_h
    m.probe_x = np.zeros((0, 5, 2), dtype="float32")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = m._probe_stats()
    assert set(out) == {f"probe/{k}_h{i}" for i in range(n_h) for k in ("p_up_std", "sigma_ratio")} | {"probe/gru_saturation"}
    assert all(np.isnan(v) for v in out.values()), "NaN for every statistic, as before NT-328"
    assert m._probe_detail == {}, "the histogram guard failed on its own and kept nothing"


def test_failed_telemetry_writes_log_once_with_a_traceback_then_are_only_counted(tmp_path, caplog):
    m, _ = _monitor(tmp_path)
    (tmp_path / "blocker").write_text("a file, not a directory")
    m.log.path = tmp_path / "blocker" / "alarms.jsonl"
    records = []

    class _H(logging.Handler):
        def emit(self, record):
            records.append(record)

    lg = logging.getLogger("neural_trade.training.monitor")
    h = _H(logging.WARNING)
    lg.addHandler(h)
    try:
        for i in range(5):
            m._append("steps.jsonl", {"step": i})
    finally:
        lg.removeHandler(h)
    assert m.n_write_errors == 5
    warns = records
    assert len(warns) == 1 and warns[0].exc_info


# ---------------------------------------------------------------------- one legend, never two same-coloured entries unlabelled
def _legend_entries(fig):
    """{legend id: [(group, group title, name, colour)]} of the entries the figure shows in its legends."""
    out = {}
    for t in fig.data:
        if t.showlegend is False or t.name is None or t.type == "table":
            continue
        if t.showlegend is None and t.type not in ("scatter", "bar"):
            continue
        col = getattr(getattr(t, "line", None), "color", None) or getattr(getattr(t, "marker", None), "color", None)
        title = t.legendgrouptitle.text if t.legendgrouptitle is not None else None
        out.setdefault(t.legend or "legend", []).append((t.legendgroup or t.name, title, t.name, col))
    return out


def _all_views(full_run, tmp_path):
    v = RunView(full_run)
    wide = RunView(_wide_run(tmp_path, "legend_wide"))
    figs = [fn(x) for x in (v, wide) for fn in (L.loss_figure, L.gradient_figure, L.saturation_figure,
                                                L.baseline_figure, L.distribution_figure)]
    return figs


def test_no_legend_group_holds_two_entries_of_one_colour_and_shared_colours_sit_under_group_titles(full_run, tmp_path):
    for fig in _all_views(full_run, tmp_path):
        for legend, entries in _legend_entries(fig).items():
            by_group = {}
            for group, _title, name, col in entries:
                by_group.setdefault(group, []).append((name, col))
            for group, items in by_group.items():
                # a horizon's validation and training line ("h0", "h0 train") share its colour by the theme's rule
                keys = [(n[: -len(" train")] if n.endswith(" train") else n, c) for n, c in items]
                cols = [c for _, c in keys]
                assert len(cols) == len(set(map(str, cols))) or len(set(k[0] for k in keys)) < len(keys), (legend, group, items)
            seen = {}
            for group, title, name, col in entries:
                seen.setdefault(str(col), []).append((group, title, name))
            for col, users in seen.items():
                names = {n[: -len(" train")] if n.endswith(" train") else n for _, _, n in users}
                groups = {g for g, _, _ in users}
                if len(groups) > 1 and len(names) > 1 and col not in ("None", str(T.NEUTRAL)):
                    assert all(t for _, t, _ in users), (legend, col, users)      # same colour, other group: it has a title
                    assert len({t for _, t, _ in users}) == len(groups), (legend, col, users)


def test_the_loss_figure_titles_its_term_groups(full_run, tmp_path):
    fig = L.loss_figure(RunView(_wide_run(tmp_path, "titled")))
    titles = {t.legendgrouptitle.text for t in fig.data if t.legendgrouptitle is not None and t.legendgrouptitle.text}
    assert {"physics terms", "regularisers", "total loss"} <= titles
    reg = [t for t in fig.data if t.legendgroup == "regularisers"]
    phys = [t for t in fig.data if t.legendgroup == "physics terms"]
    assert {"reg", "inter_reg"} <= {t.name for t in reg} and len(phys) == 6
    assert fig.layout.legend.groupclick == "toggleitem"
