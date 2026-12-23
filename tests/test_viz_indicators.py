"""Learned indicators: the period figures (evolution, every family, table, applied periods, period_init.json)
and the discovered indicators drawn on price against the textbook defaults (NT-043), whose lines are the layer's maths."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neural_trade.core.config import Config as _Config
from tests.pre_d073 import PRE_D073
from neural_trade.visualization import discovered_indicators as DI
from neural_trade.visualization import stats as S
from neural_trade.visualization import theme as T
from neural_trade.visualization.indicator_evolution import (
    COPY_COLORS, applied_periods, configured_periods, indicator_applied_periods, indicator_evolution,
    indicator_family_periods, indicator_summary, label,
)


def Config(**kw):
    """This module pins the pre-NT-047 default (close-only input, the four families):
    the figure logic is default-agnostic and the fixtures enumerate the 18 historical
    periods; the OHLCV default is pinned by tests/test_ohlcv_input.py."""
    kw.setdefault("INPUT_SERIES", ["close"])
    kw.setdefault("INDICATOR_FAMILIES", {})
    for key, value in PRE_D073.items():  # NT-323 (D-073): and the pre-D-073 network (no variance context)
        kw.setdefault(key, value)
    return _Config(**kw)


H = ("h0", "h1", "h2")
NAMES = list(configured_periods(Config()))


def _rows(n=20, seed=3, drift=None, noise=0.02, vl_noise=0.05):
    """metrics.jsonl-style rows: every period drifts from its configured start; val loss falls."""
    rng = np.random.default_rng(seed)
    start = configured_periods(Config())
    drift = drift or {}
    rows = []
    for e in range(n):
        row = {"epoch": e, "val_loss": 5 - 0.05 * e + vl_noise * rng.normal()}
        for c, s0 in start.items():
            row[f"period/{c}"] = s0 * (1 + drift.get(c, -0.01) * (e + 1)) * (1 + noise * rng.normal())
        rows.append(row)
    return rows


def _panel_traces(fig, r, c):
    sp = fig.get_subplot(r, c)
    xa, ya = sp.xaxis.plotly_name.replace("axis", ""), sp.yaxis.plotly_name.replace("axis", "")
    return [t for t in fig.data if (t.xaxis or "x") == xa and (t.yaxis or "y") == ya and t.x is not None
            and any(v is not None for v in t.x)]


# ------------------------------------------------------------------ finding 11: the baseline is the start
def test_change_is_measured_from_the_configured_start_not_from_epoch_1():
    rows = [{"epoch": 0, "val_loss": 5.0, "period/ma_period_0": 4.0}, {"epoch": 1, "val_loss": 4.9,
                                                                       "period/ma_period_0": 3.0}]
    s = indicator_summary(rows, Config())
    assert s.loc["ma_period_0", "start"] == 5.0                # MA_SPANS[0]: where the logit is initialised
    assert s.loc["ma_period_0", "change %"] == pytest.approx(-40.0)    # old code: -25 (from epoch 1)
    assert s.loc["ma_period_0", "max"] == 5.0 and s.attrs["change_from"] == "config"
    fig = indicator_evolution(rows, Config())
    line = next(t for t in _panel_traces(fig, 1, 1) if t.type == "scatter" and t.mode == "lines+markers")
    assert line.x[0] == 0 and line.y[0] == 5.0 and line.marker.symbol[0] == "circle-open"
    assert any("Change of each base period, configured start" in (a.text or "") for a in fig.layout.annotations)


def test_without_a_start_the_change_is_from_epoch_1_and_says_so():
    rows = [{"epoch": 0, "period/ma_period_0": 4.0}, {"epoch": 1, "period/ma_period_0": 3.0}]
    s = indicator_summary(rows)
    assert "start" not in s.columns and s.loc["ma_period_0", "change %"] == pytest.approx(-25.0)
    fig = indicator_evolution(rows)
    assert any("end of epoch 1" in (a.text or "") for a in fig.layout.annotations)


def test_a_metrics_path_without_config_uses_the_runs_config_yaml(tmp_path):
    """The notebooks call the figure with the config and the table without it: both must measure
    change from the same start (the table used to show +49.6% for macd_1_slow, the figure +66.6%)."""
    rows = _rows(n=10)
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    Config(MA_SPANS=[6, 10, 30]).to_yaml(tmp_path / "config.yaml")
    bare = indicator_summary(tmp_path / "metrics.jsonl")
    assert bare.attrs["change_from"] == "config" and bare.loc["ma_period_0", "start"] == 6.0
    given = indicator_summary(tmp_path / "metrics.jsonl", Config(MA_SPANS=[6, 10, 30]))
    pd.testing.assert_series_equal(bare["change %"], given["change %"])
    assert "near bound" in bare.columns                                  # the clip bounds came with it
    fig = indicator_evolution(tmp_path / "metrics.jsonl")
    assert any("configured start to epoch 10" in (a.text or "") for a in fig.layout.annotations)
    (tmp_path / "config.yaml").write_text("not: [a, mapping", encoding="utf-8")   # unreadable: epoch-1 fallback
    assert indicator_summary(tmp_path / "metrics.jsonl").attrs["change_from"] == "epoch 1"


def test_change_labels_print_start_and_end_alike():
    rows = [{"epoch": e, "val_loss": 5.0 - e / 10, "period/ma_period_0": v, "period/rsi_period_1": w}
            for e, (v, w) in enumerate(zip([4.77, 3.5, 2.9], [14.96, 15.3, 15.72]))]
    fig = indicator_evolution(rows)                                      # no start known: from epoch 1
    text = {t.name: t.text[0] for t in _panel_traces(fig, 3, 1) if t.type == "bar"}
    assert text == {"ma_period_0": "4.8 → 2.9", "rsi_period_1": "15.0 → 15.7"}


def test_telemetry_does_not_import_the_plotting_code():
    import inspect

    from neural_trade.core import indicator_periods
    from neural_trade.telemetry import epoch_logger
    from neural_trade.visualization import indicator_evolution as ie

    assert "visualization" not in inspect.getsource(epoch_logger)
    assert ie.configured_periods is indicator_periods.configured_periods is epoch_logger.configured_periods
    assert ie.PERIOD_INIT_FILE == epoch_logger.PERIOD_INIT_FILE == "period_init.json"


def test_period_init_json_is_the_start_and_flags_a_warm_start(tmp_path):
    rows = _rows(n=3)
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    start = configured_periods(Config())
    start["ma_period_0"] = 8.0                                 # warm start: not the configured 5
    (tmp_path / "period_init.json").write_text(json.dumps({"periods": start, "matches_config": False}))
    s = indicator_summary(tmp_path / "metrics.jsonl", Config())
    last = rows[-1]["period/ma_period_0"]
    assert s.loc["ma_period_0", "start"] == 8.0
    assert s.loc["ma_period_0", "change %"] == pytest.approx(100 * (last - 8.0) / 8.0)
    fig = indicator_evolution(tmp_path / "metrics.jsonl", Config())
    assert any("warm start" in (t.name or "") for t in fig.data)


def test_epoch_logger_records_the_periods_when_training_begins(tf, tmp_path):
    from neural_trade.telemetry.epoch_callback import JsonlEpochLogger

    class _Layer:
        def __init__(self, periods, config):
            self.periods, self.config = periods, config

        def get_learned_parameters(self):
            return dict(self.periods)

    cfg = Config()
    cb = JsonlEpochLogger(tmp_path, indicator_layer=_Layer(configured_periods(cfg), cfg))
    cb.on_train_begin()
    rec = json.loads((tmp_path / "period_init.json").read_text(encoding="utf-8"))
    assert rec["matches_config"] is True and rec["periods"]["macd_1_slow"] == 35.0
    assert not (tmp_path / "metrics.jsonl").exists()          # no fake epoch row
    warm = dict(configured_periods(cfg), ma_period_0=3.3)
    cb.indicator_layer = _Layer(warm, cfg)
    cb.on_train_begin()                                       # a second fit() of the same logger: kept
    assert json.loads((tmp_path / "period_init.json").read_text())["matches_config"] is True
    cb2 = JsonlEpochLogger(tmp_path / "w", indicator_layer=_Layer(warm, cfg))
    cb2.on_train_begin()
    assert json.loads((tmp_path / "w" / "period_init.json").read_text())["matches_config"] is False
    assert cb.n_errors == 0 and cb2.n_errors == 0
    model, _ = _tiny_indicator_model(tf, cfg)                  # the real layer, freshly built from the config
    cb3 = JsonlEpochLogger(tmp_path / "real", indicator_layer=model.get_layer("learnable_indicators"))
    cb3.on_train_begin()
    rec = json.loads((tmp_path / "real" / "period_init.json").read_text())
    assert rec["matches_config"] is True and cb3.n_errors == 0
    assert rec["periods"] == pytest.approx(configured_periods(cfg), rel=1e-5)


# ------------------------------------------------------------------ finding 67: correlation beyond the trend
def test_correlation_panel_uses_epoch_to_epoch_changes_against_a_noise_band():
    n = 20
    wiggle_a = [(-1) ** e for e in range(n)]                          # changes +-2, +-2, ...
    wiggle_b = np.cumsum([0] + [1 if (e // 2) % 2 == 0 else -1 for e in range(n - 1)])   # changes 1, 1, -1, -1
    rows = [{"epoch": e, "val_loss": 5 - 0.1 * e + 0.05 * wiggle_a[e],
             "period/rsi_period_0": 9 - 0.15 * e + 0.05 * wiggle_b[e]} for e in range(n)]
    s = indicator_summary(rows, Config())
    r = s.loc["rsi_period_0"]
    assert r["corr with val loss"] > 0.9 and r["r with epoch"] < -0.9      # the shared training trend
    band = S.corr_null_r(n - 1)                                             # r units, not Fisher z
    assert abs(r["r of changes"]) < band                                     # nothing beyond it
    fig = indicator_evolution(rows, Config())
    bars = [t for t in _panel_traces(fig, 3, 2) if t.type == "bar"]
    assert len(bars) == 1 and bars[0].x[0] == pytest.approx(r["r of changes"], abs=1e-6)
    assert bars[0].name == "Δ in noise"
    levels = next(t for t in _panel_traces(fig, 3, 2) if t.type == "scatter")
    assert levels.x[0] == pytest.approx(r["corr with val loss"], abs=1e-6)
    rect = next(sh for sh in fig.layout.shapes if sh.type == "rect")
    assert rect.x0 == pytest.approx(-band) and rect.x1 == pytest.approx(band)
    assert not any(c in (T.SERIES[0], T.SERIES[1]) for t in bars for c in [t.marker.color])


def _rows_with_r_of_changes(n, r, seed=5):
    """``n`` epochs whose epoch-to-epoch changes of RSI #0 and of val loss correlate at exactly ``r``."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n - 1)
    a -= a.mean()
    a /= np.linalg.norm(a)
    b = rng.normal(size=n - 1)
    b -= b.mean() + (b @ a) * a
    b /= np.linalg.norm(b)
    y = r * a + math.sqrt(1 - r * r) * b
    vl = 5 - 0.05 * np.arange(n) + 0.05 * np.concatenate([[0.0], np.cumsum(a)])
    per = 14 - 0.1 * np.arange(n) + 0.5 * np.concatenate([[0.0], np.cumsum(y)])
    return [{"epoch": e, "val_loss": float(vl[e]), "period/rsi_period_0": float(per[e])} for e in range(n)]


@pytest.mark.parametrize("n, r, band, printed, cls", [
    (20, 0.47, 0.4542, "±0.45", "Δ beyond noise"),   # Fisher-z half-width 0.49: 0.47 was greyed out
    (20, 0.40, 0.4542, "±0.45", "Δ in noise"),
    (8, 0.85, 0.7531, "±0.75", "Δ beyond noise"),    # 7 changes: the z-scale band was ±0.98
])
def test_noise_band_is_on_the_r_scale_it_is_drawn_on(n, r, band, printed, cls):
    """Final check, finding 9: the band is the 95% no-relation half-width of r (tanh of the Fisher-z
    half-width, 0.45 for 19 changes), not the Fisher-z half-width itself (0.49), which greyed out
    bars between the two as 'in noise' and printed the wrong threshold."""
    rows = _rows_with_r_of_changes(n, r)
    s = indicator_summary(rows, Config())
    assert s.loc["rsi_period_0", "r of changes"] == pytest.approx(r, abs=1e-9)
    assert s.attrs["n_changes"] == n - 1
    fig = indicator_evolution(rows, Config())
    rect = next(sh for sh in fig.layout.shapes if sh.type == "rect")
    assert rect.x1 == pytest.approx(band, abs=1e-4) and rect.x0 == pytest.approx(-band, abs=1e-4)
    assert rect.x1 == pytest.approx(S.corr_null_r(n - 1)) == pytest.approx(math.tanh(S.corr_null(n - 1)))
    title = fig.get_subplot(3, 2).xaxis.title.text
    assert f"shaded {printed} = no relation at 95% ({n - 1} epoch-to-epoch changes)" in title
    bars = [t for t in _panel_traces(fig, 3, 2) if t.type == "bar"]
    assert [t.name for t in bars] == [cls]


def test_correlations_are_nan_below_eight_epochs():
    s = indicator_summary(_rows(n=5), Config())
    assert s[["corr with val loss", "r with epoch", "r of changes"]].isna().all().all()
    fig = indicator_evolution(_rows(n=5), Config())
    assert any("needs 8+ epochs" in (a.text or "") for a in fig.layout.annotations)


# ------------------------------------------------------------------ finding 68 / 71: readable change panel
def test_change_panel_is_a_sorted_labelled_bar_chart_sharing_rows_with_the_correlation_panel():
    fig = indicator_evolution(_rows(), Config())
    bars = [t for t in _panel_traces(fig, 3, 1) if t.type == "bar"]
    assert len(bars) == 18 and {b.name for b in bars} == set(NAMES)    # one bar per period, raw id as name
    xs = [b.x[0] for b in bars]
    assert xs == sorted(xs)                                            # sorted by change
    labels = [b.y[0] for b in bars]
    assert "MACD #1 slow" in labels and "RSI #2" in labels and "ma_period_0" not in labels
    assert all("→" in b.text[0] for b in bars)                    # "start -> last" on every bar
    ya1, ya2 = fig.get_subplot(3, 1).yaxis, fig.get_subplot(3, 2).yaxis
    assert list(ya1.categoryarray) == labels == list(ya2.categoryarray)


def test_family_panels_name_each_copy_by_its_start_and_use_a_per_panel_legend():
    fig = indicator_evolution(_rows(), Config())
    ma = [t for t in _panel_traces(fig, 1, 1) if t.showlegend is not False]
    assert [t.name for t in ma] == ["#0: 5", "#1: 10", "#2: 30"]
    assert {t.legend for t in ma} == {"legend2"} and fig.layout.legend2.title.text.startswith("<b>Moving-average")
    macd_keys = {t.name for t in fig.data if t.legend == "legend3" and t.showlegend is not False}
    assert macd_keys == {"#0: 12/26/9", "#1: 5/35/5", "#2: 8/17/9"}
    # the MACD role keys live in the figure-wide legend, so the MACD heading fits a narrow output
    roles = {t.name: t for t in fig.data if (t.name or "").startswith("MACD ") and t.legend in (None, "legend")}
    assert set(roles) == {"MACD fast", "MACD slow", "MACD signal"}
    assert [roles[f"MACD {r}"].line.dash for r in ("fast", "slow", "signal")] == ["solid", "dash", "dashdot"]


def _heading_px(fig, legend_id):
    """Width of a per-panel heading, calibrated on Edge renders: bold 12 px title at ~5.8 px a
    character, then ~36 px of key and gaps plus ~5 px a character per entry."""
    title = fig.layout[legend_id].title.text.replace("<b>", "").replace("</b>", "").strip()
    names = [t.name for t in fig.data if t.legend == legend_id and t.showlegend is not False]
    return 5.8 * len(title) + 20 + sum(36 + 5.0 * len(nm) for nm in names)


def test_headings_fit_a_1100_px_output():
    """At 1100 px the right column leaves ~450 px for a heading: a wider heading pushed the right
    margin (squashing the right column) or ran into the next heading."""
    rows = _rows(drift={"rsi_period_1": 0.0})
    rows = [dict(r, **{"period/rsi_period_1": 14 + (-1) ** e * 0.3 * (1 + e % 3)}) for e, r in enumerate(rows)]
    for r_, e in zip(rows, range(len(rows))):                 # one period tracks val loss: both bar keys show
        r_["val_loss"] = 5 - 0.05 * e + 0.3 * (-1) ** e * (1 + e % 3)
    app = _applied_frame(rows)
    fig = indicator_evolution(rows, Config(), applied=app)
    assert {t.name for t in fig.data if t.legend == "legend6"} == {"Δ in noise", "Δ beyond noise",
                                                                    "levels (shared trend)"}
    for legend_id in ("legend2", "legend3", "legend4", "legend5", "legend6"):
        assert _heading_px(fig, legend_id) < 445, legend_id
    top = [t.name for t in fig.data if t.legend in (None, "legend") and t.showlegend is not False and t.name]
    assert sum(80 + 5.0 * len(nm) for nm in top) < 2 * 1000           # two rows at most above the panels
    assert fig.layout.margin.t >= 160                                  # room for the title, 3 lines and 2 rows


# ------------------------------------------------------------------ finding 69: log axes
def test_family_panels_are_log_scaled_with_explicit_ticks():
    fig = indicator_evolution(_rows(), Config())
    for r, c in ((1, 1), (1, 2), (2, 1), (2, 2)):
        ya = fig.get_subplot(r, c).yaxis
        assert ya.type == "log" and len(ya.tickvals) >= 2
        assert list(ya.ticktext) == [f"{t:g}" for t in ya.tickvals]
        lo, hi = 10 ** ya.range[0], 10 ** ya.range[1]
        assert all(lo <= t <= hi for t in ya.tickvals)
        assert "log" in ya.title.text


# ------------------------------------------------------------------ finding 70: clip bounds
def test_clip_ceiling_is_drawn_only_where_a_period_nears_it_and_flagged():
    drift = {"macd_1_slow": 0.35 / 20 * 1.0}                  # 35 -> ~58 bars: 97% of the 60-bar ceiling
    rows = _rows(drift=drift, noise=0.0)
    rows[-1]["period/macd_1_slow"] = 58.3
    s = indicator_summary(rows, Config())
    assert s.loc["macd_1_slow", "near bound"] == "ceiling"
    assert s.loc["macd_1_slow", "headroom %"] == pytest.approx(100 * (60 / 58.3 - 1))
    assert (s.drop("macd_1_slow")["near bound"] == "").all()
    fig = indicator_evolution(rows, Config())
    ceil = [t for t in fig.data if t.name == "clip ceiling"]
    macd_y = fig.get_subplot(1, 2).yaxis.plotly_name.replace("axis", "")
    assert len(ceil) == 1 and ceil[0].yaxis == macd_y and list(ceil[0].y) == [60.0, 60.0]
    assert any(t.name == "clip bound (base periods)" for t in fig.data)
    # the flag is part of the ceiling's own label, above the line and ending at the last epoch: no
    # arrow box over the other MACD lines
    note = next(a for a in fig.layout.annotations if "MACD #1 slow ends at 97% of it" in (a.text or ""))
    assert note.text.startswith("clip ceiling 60 bars = lookback") and not note.showarrow
    assert note.x == 20 and note.xanchor == "right" and note.yanchor == "bottom"
    assert note.y == pytest.approx(np.log10(60)) and note.yref == macd_y
    ya = fig.get_subplot(1, 2).yaxis
    assert 10 ** ya.range[1] > 60 * 1.05                    # room above the ceiling for the label
    bar = next(t for t in _panel_traces(fig, 3, 1) if t.name == "macd_1_slow")
    assert bar.text[0] == "35.0 → 58.3 at ceiling"


def test_markers_are_not_cut_at_the_panel_edges():
    fig = indicator_evolution(_rows(), Config())
    for r, c in ((1, 1), (1, 2), (2, 1), (2, 2)):
        ya = fig.get_subplot(r, c).yaxis
        ys = np.concatenate([np.asarray(t.y, float) for t in _panel_traces(fig, r, c)])
        ys = ys[np.isfinite(ys)]
        assert 10 ** ya.range[0] < ys.min() / 1.03 and 10 ** ya.range[1] > ys.max() * 1.03


# ------------------------------------------------------------------ readability guarantees
def test_colours_by_role_no_dotted_lines_no_empty_panels_and_size_budget():
    fig = indicator_evolution(_rows(n=200), Config())
    assert T.empty_panels(fig) == []
    colours = set()
    for t in fig.data:
        for c in (getattr(t.line, "color", None) if hasattr(t, "line") else None, t.marker.color):
            colours.update(c if isinstance(c, (list, tuple)) else [c])
        if hasattr(t, "line") and t.line.dash is not None:
            assert t.line.dash != "dot", t.name                 # dotted means training everywhere
    assert not colours & {T.HORIZON_COLORS[h] for h in H}
    assert len(fig.to_json()) < 600_000
    text = fig.layout.title.text
    assert "base" in text.lower() and "tanh" in text             # says what the plotted value is


def test_registry_entry_still_takes_the_old_minimal_frame():
    from neural_trade.registries.visualizations import Visualizations

    df = pd.DataFrame({"epoch": [0, 1], "ma_period_0": [5.0, 5.2], "change_ma_period_0": [None, 4.0]})
    fig = Visualizations.build("indicator_evolution", df, Config())
    assert "ma_period_0" in {t.name for t in fig.data}
    notes = [a.text for a in fig.layout.annotations]
    assert "not in this log" in notes                              # the MACD / RSI / BB panels say so


def test_legacy_params_csv(tmp_path):
    rows = _rows(n=10)
    df = pd.DataFrame([{**{k.split("/", 1)[1]: v for k, v in r.items() if k.startswith("period/")},
                        "epoch": r["epoch"], "log_val_loss": r["val_loss"], "change_ma_period_0": 0.0}
                       for r in rows])
    df.to_csv(tmp_path / "indicator_params_history.csv", index=False)
    s = indicator_summary(tmp_path / "indicator_params_history.csv", Config())
    assert len(s) == 18 and s["corr with val loss"].notna().all()
    assert T.empty_panels(indicator_evolution(tmp_path / "indicator_params_history.csv", Config())) == []


def _legend_id(fig, title_part):
    hits = []
    for name in fig.layout:
        if not str(name).startswith("legend") or name == "legend":
            continue
        text = fig.layout[name].title.text or ""
        if title_part in text:
            hits.append(name)
    assert len(hits) == 1, hits
    return hits[0]


def test_family_periods_draw_atr_copies_and_a_keltner_role_dash():
    """Every logged family gets a panel. ATR's three copies keep copy colours; Keltner's two roles
    use different dashes and one legend entry. The 3x2 figure is a different function."""
    from neural_trade.registries.visualizations import Visualizations

    rows = []
    for e in range(3):
        rows.append({
            "epoch": e, "val_loss": 2.0 - 0.1 * e,
            "period/atr_period_0": 14.0 + e, "period/atr_period_1": 21.0 + e, "period/atr_period_2": 28.0 + e,
            "period/keltner_0_period": 20.0 + e, "period/keltner_0_atr_period": 10.0 + e,
            "period/ma_period_0": 5.0 + 0.1 * e, "period/macd_1_slow": 35.0 - e,
        })
    start = {"atr_period_0": 14.0, "atr_period_1": 21.0, "atr_period_2": 28.0,
             "keltner_0_period": 20.0, "keltner_0_atr_period": 10.0,
             "ma_period_0": 5.0, "macd_1_slow": 35.0}
    fig = indicator_family_periods(rows, Config(), start=start, applied={"ignored": True})
    assert Visualizations.get("indicator_family_periods") is indicator_family_periods
    built = Visualizations.build("indicator_family_periods", rows, Config(), start=start)
    assert built.layout.title.text == fig.layout.title.text
    assert T.empty_panels(fig) == []
    assert sum(str(name).startswith("yaxis") for name in fig.layout) == 4
    assert "Not in this log: rsi, bb" in fig.layout.title.text
    ma, macd, atr, kel = (_legend_id(fig, s) for s in
                          ("Moving-average", "MACD periods", "ATR periods", "Keltner"))
    assert fig.layout[ma].y > fig.layout[macd].y > fig.layout[atr].y > fig.layout[kel].y

    def learned(leg):
        return [t for t in fig.data if t.legend == leg and t.mode == "lines+markers"]

    atr_lines = learned(atr)
    assert [t.name for t in atr_lines if t.showlegend is not False] == ["#0", "#1", "#2"]
    assert [t.line.color for t in atr_lines] == list(COPY_COLORS)
    assert {t.line.dash for t in atr_lines} == {"solid"}
    books = [t for t in fig.data if t.legend == atr and t.mode == "lines"]
    assert len(books) == 3 and {t.line.dash for t in books} == {"6px,4px"}
    assert all(t.showlegend is False and t.y[0] == t.y[-1] for t in books)

    kel_lines = learned(kel)
    assert len(kel_lines) == 2 and {t.line.dash for t in kel_lines} == {"solid", "dash"}
    assert {t.line.color for t in kel_lines} == {COPY_COLORS[0]}
    assert [t.showlegend for t in kel_lines].count(True) == 1
    slow = learned(macd)
    assert len(slow) == 1 and slow[0].name == "#1" and slow[0].line.dash == "dash"
    assert slow[0].line.color == COPY_COLORS[1]

    colours = set()
    for t in fig.data:
        for c in (getattr(t.line, "color", None) if hasattr(t, "line") else None, getattr(t.marker, "color", None)):
            colours.update(c if isinstance(c, (list, tuple)) else [c])
        if hasattr(t, "line") and t.line.dash is not None:
            assert t.line.dash != "dot", t.name
    assert not colours & {T.HORIZON_COLORS[h] for h in H}
    assert "RSI" not in fig.layout.title.text and "Bollinger" not in "".join(
        (fig.layout[n].title.text or "") for n in fig.layout if str(n).startswith("legend"))


def test_family_periods_with_no_columns_names_the_empty_log():
    fig = indicator_family_periods([{"epoch": 0, "val_loss": 1.0}], Config())
    assert "no learned periods in this log" in fig.layout.title.text
    assert any("no learned periods in this log" in (a.text or "") for a in fig.layout.annotations)
    assert sum(str(name).startswith("yaxis") for name in fig.layout) == 1


# ------------------------------------------------------------------ finding 12: the applied periods
def _tiny_indicator_model(tf, cfg):
    from neural_trade.models.layers.learnable_indicators import LearnableIndicators

    L = tf.keras.layers
    inp = tf.keras.Input(shape=(cfg.LOOKBACK,))
    r = L.Reshape((cfg.LOOKBACK, 1))(inp)
    feat = L.Concatenate()([L.GlobalAveragePooling1D()(r), L.GlobalMaxPooling1D()(r)])
    meta = L.Dense(18, activation="tanh", kernel_initializer=tf.keras.initializers.RandomNormal(stddev=2.0, seed=1),
                   bias_initializer=tf.keras.initializers.Constant(0.1))(feat)
    out = LearnableIndicators(cfg, name="learnable_indicators")([inp, meta])
    return tf.keras.Model(inp, out), tf.keras.Model(inp, meta)


def test_applied_periods_match_the_layer_and_use_the_window_normaliser(tf):
    from neural_trade.data.scaling import WindowNormalizer

    cfg = Config()
    model, meta = _tiny_indicator_model(tf, cfg)
    rng = np.random.default_rng(1)
    raw = 30000 + np.cumsum(rng.normal(0, 20, (64, cfg.LOOKBACK)), axis=1).astype("float32")
    norm = WindowNormalizer("window_relative", 250.0)
    Xn = norm.transform(raw, raw[:, -1])
    app = applied_periods(model, Xn)
    layer = model.get_layer("learnable_indicators")
    adj = tf.constant(meta(Xn).numpy())
    for j, (name, var) in enumerate(zip(layer.get_learned_parameters(), layer.get_indicator_trainable_variables())):
        alpha = layer._alpha(var, adj, j).numpy()                 # what the layer applies to each window
        np.testing.assert_allclose(app[name].to_numpy(), 2.0 / (alpha + 1e-8) - 1.0, rtol=2e-4)
    assert app.attrs["base"] == pytest.approx(layer.get_learned_parameters())
    assert app.shape == (64, 18) and (app.std() > 0).all()        # the period really differs per window

    class _Predictor:                                              # a serving.Predictor: normalises raw windows
        def __init__(self):
            self.model = model
            self.bundle = type("B", (), {"normalizer": norm})()

    via_predictor = applied_periods(_Predictor(), raw, block="test")
    np.testing.assert_allclose(via_predictor.to_numpy(), app.to_numpy(), rtol=1e-5)
    assert via_predictor.attrs["block"] == "test" and via_predictor.attrs["n"] == 64


def _applied_frame(rows, n=500, seed=0):
    rng = np.random.default_rng(seed)
    base = {k.split("/", 1)[1]: v for k, v in rows[-1].items() if k.startswith("period/")}
    app = pd.DataFrame({c: b * np.exp(rng.normal(0.1, 0.15, n)) for c, b in base.items()})
    app.attrs.update(base=base, n=n, block="test", meta_scale=0.5)
    return app


def test_applied_periods_in_the_table_the_evolution_figure_and_their_own_figure():
    rows = _rows(drift={"macd_1_slow": 0.02})                     # 35 -> 49 bars: applied p95 passes 60
    app = _applied_frame(rows)
    s = indicator_summary(rows, Config(), applied=app)
    p50 = float(np.median(app["bb_period_2"]))
    assert s.loc["bb_period_2", "applied p50"] == pytest.approx(p50)
    assert s.loc["bb_period_2", "applied p50 vs base %"] == pytest.approx(
        100 * (p50 / app.attrs["base"]["bb_period_2"] - 1))
    fig = indicator_evolution(rows, Config(), applied=app)
    diamonds = [t for t in fig.data if t.name == "applied median"]
    assert len(diamonds) == 4 and all(min(t.x) > 20.4 for t in diamonds)       # in the strip right of epoch 20
    assert "served weights = epoch 20 (the last)" in fig.layout.title.text
    assert any((t.name or "").startswith("median applied period, epoch 20 weights, 500 test windows")
               for t in fig.data)
    # MACD: one column and one diamond shape per role, keyed with the role's line in the top legend
    macd_x = fig.get_subplot(1, 2).xaxis.plotly_name.replace("axis", "")
    macd = next(t for t in diamonds if t.xaxis == macd_x)
    by_role = {}
    for xv, sym, txt in zip(macd.x, macd.marker.symbol, macd.text):
        by_role.setdefault(txt.split(":")[0].split()[-1], set()).add((xv, sym))
    assert {r: len(v) for r, v in by_role.items()} == {"fast": 1, "slow": 1, "signal": 1}   # 3 copies share each
    cols = {r: next(iter(v)) for r, v in by_role.items()}
    assert cols["fast"][0] < cols["slow"][0] < cols["signal"][0]
    assert [cols[r][1] for r in ("fast", "slow", "signal")] == ["diamond", "diamond-wide", "diamond-tall"]
    keys = {t.name: t.marker.symbol for t in fig.data if (t.name or "").startswith("MACD ")}
    assert keys == {"MACD fast": "diamond", "MACD slow": "diamond-wide", "MACD signal": "diamond-tall"}
    assert any(sh.type == "rect" and sh.x0 > 20 for sh in fig.layout.shapes)       # the shaded strip
    g = indicator_applied_periods(app, Config())
    assert T.empty_panels(g) == [] and len(g.to_json()) < 600_000
    cats = list(g.layout.yaxis.categoryarray)
    assert len(cats) == 18 and cats[-1] == "MA #0" and cats[0] == "BB #2"     # MA on top, BB at the bottom
    base_trace = next(t for t in g.data if (t.name or "").startswith("base period"))
    assert list(base_trace.x) == pytest.approx([app.attrs["base"][c] for c in NAMES], rel=1e-6)
    assert any(sh.x0 == 60 for sh in g.layout.shapes)                      # the lookback line
    # the two whisker keys are drawn at their own widths (constant item sizing drew both 5 px wide)
    assert g.layout.legend.itemsizing == "trace"
    widths = {t.name: t.line.width for t in g.data if t.name in ("middle 50% of windows", "5-95% of windows")}
    assert widths == {"middle 50% of windows": 8, "5-95% of windows": 2}
    assert g.layout.title.text.count("<br>") == 2                  # title, then the subtitle on two lines


def test_served_epoch_is_found_by_matching_the_base_periods():
    rows = _rows()
    app = _applied_frame(rows[:12])                  # base periods of epoch 12 (the served checkpoint)
    fig = indicator_evolution(rows, Config(), applied=app)
    assert "served weights = epoch 12," in fig.layout.title.text
    served = [sh for sh in fig.layout.shapes if sh.type == "line" and sh.x0 == 12]
    assert len(served) == 4 and all(sh.line.dash in (None, "solid") for sh in served)   # not dashed like a bound
    key = next(t for t in fig.data if t.name == "served weights (epoch 12)")
    assert key.line.color == served[0].line.color
    diamonds = [t for t in fig.data if t.name == "applied median"]
    assert diamonds and all(min(t.x) > 20.4 for t in diamonds)       # right of the last epoch, not over the lines
    assert all("served weights (epoch 12)" in txt for t in diamonds for txt in t.text)
    other = _applied_frame(rows)
    other.attrs["base"] = {k: v * 1.3 for k, v in other.attrs["base"].items()}
    fig = indicator_evolution(rows, Config(), applied=other)
    assert "matches no logged epoch" in fig.layout.title.text
    assert not [t for t in fig.data if t.name == "applied median"]


# ------------------------------------------------------------------ NT-043: the discovered indicators on price
# The served base periods of the reference run 20260924T182915Z (epoch 19): off every textbook value.
SERVED = {"ma_period_0": 4.07, "ma_period_1": 7.37, "ma_period_2": 18.89, "macd_0_fast": 6.67, "macd_0_slow": 32.32,
          "macd_0_signal": 7.29, "macd_1_fast": 4.07, "macd_1_slow": 58.91, "macd_1_signal": 5.42,
          "macd_2_fast": 4.51, "macd_2_slow": 22.31, "macd_2_signal": 8.90, "rsi_period_0": 6.66,
          "rsi_period_1": 15.45, "rsi_period_2": 23.69, "bb_period_0": 9.59, "bb_period_1": 21.21,
          "bb_period_2": 27.16}
PCT_B = [21, 25, 29]                    # the %B channel of each Bollinger copy, in the layer's order
PERIOD_HEADINGS = {"Moving average periods over training", "RSI periods over training",
                   "Bollinger periods over training", "MACD fast periods over training",
                   "MACD slow periods over training", "MACD signal periods over training"}


def _block(n=400, L=60, seed=11, level=100_000.0):
    """Raw close windows of a random walk, one per bar (WINDOW_STEP 1), as split_arrays gives them."""
    close = level + np.cumsum(np.random.default_rng(seed).normal(0, 25, n + L - 1))
    return np.lib.stride_tricks.sliding_window_view(close, L).astype("float32")


def _fig_on(n=400, *, window="last", **kw):
    """(windows, applied, metrics rows, figure): the served base = the last logged epoch (epoch 20)."""
    rows = _rows(n=20)
    X = _block(n=n)
    app = _applied_frame(rows, n=n)
    return X, app, rows, DI.discovered_indicators(X, Config(), applied=app, metrics=rows, window=window, **kw)


def _heading(lg) -> str:
    return re.sub(r"<[^>]+>", "", lg.title.text or "").strip()


def _legend_of(fig, heading) -> str:
    """The id of the panel legend whose title (the panel's heading) is ``heading``."""
    ids = [k for k in fig.layout if k.startswith("legend") and k != "legend" and _heading(fig.layout[k]) == heading]
    assert len(ids) == 1, (heading, ids)
    return ids[0]


def _keys(fig, lid) -> dict:
    return {t.name: t for t in fig.data if t.legend == lid and t.showlegend is not False}


def _assert_channels(want, got):
    assert want.shape == got.shape
    rest = [k for k in range(want.shape[-1]) if k not in PCT_B]
    np.testing.assert_allclose(want[..., rest], got[..., rest], rtol=1e-4, atol=1e-4)
    # %B divides by 4 std + 1e-8, and std is ~1e-4 at the first bar (the variance starts at 0): float32 round-off
    np.testing.assert_allclose(want[..., PCT_B], got[..., PCT_B], atol=2e-3)


def test_ewma_is_the_layers_recurrence():
    np.testing.assert_allclose(DI.ewma([1.0, 2.0, 3.0, 4.0], 3.0), [1.0, 1.5, 2.25, 3.125])   # alpha = 2 / (3 + 1)
    two = DI.ewma(np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]), np.array([3.0, 1.0]))            # a period per series
    np.testing.assert_allclose(two, [[1.0, 1.5, 2.25], [1.0, 2.0, 3.0]], atol=1e-5)             # period 1: alpha ~1


@pytest.mark.parametrize("impl", ["matrix", "scan"])
def test_the_drawn_lines_are_the_layers_channels_at_the_same_periods(tf, impl):
    """NT-043 criterion 3: the indicator maths of the figure is the layer's own. At the served periods of the
    reference run (not the textbook ones the layer starts from), all 31 channels agree, with meta_adjust = 0 (every
    window gets the base period) and with a per-window shift (each window its own applied period, as drawn)."""
    import neural_trade.utils.math as mh
    from neural_trade.models.layers.learnable_indicators import LearnableIndicators

    cfg = Config(EWMA_IMPL=impl)
    layer = LearnableIndicators(cfg)
    rng = np.random.default_rng(5)
    x = np.cumsum(rng.normal(0, 1, (4, cfg.LOOKBACK)), axis=1).astype("float32")      # window-relative units
    layer([tf.constant(x), tf.zeros([4, 18])])
    names, logits = list(layer.get_learned_parameters()), layer.get_indicator_trainable_variables()
    for name, var in zip(names, logits):
        var.assign(mh.logit_from_period(tf.constant(SERVED[name], tf.float32)))
    assert layer.get_learned_parameters() == pytest.approx(SERVED, rel=1e-4)
    got = layer([tf.constant(x), tf.zeros([4, 18])]).numpy()
    assert got.shape == (4, cfg.LOOKBACK, 31)
    _assert_channels(DI.layer_channels(x.astype(float), SERVED), got)
    adj = tf.constant(np.tanh(rng.normal(0, 1.5, (4, 18))).astype("float32"))
    got = layer([tf.constant(x), adj]).numpy()
    per = {name: 2.0 / (layer._alpha(var, adj, j).numpy().astype(float) + 1e-8) - 1.0      # applied_periods' transform
           for j, (name, var) in enumerate(zip(names, logits))}
    assert np.ptp(per["ma_period_2"]) > 1.0                                                # the windows really differ
    _assert_channels(DI.layer_channels(x.astype(float), per), got)


def test_lines_on_the_raw_close_are_the_models_channels_mapped_back(tf):
    """The figure draws on the raw close; the layer reads (close - last close) / scale. An EWMA's weights sum to 1,
    so the MA and Bollinger lines map back as value * scale + last close, MACD as * scale, RSI and %B unchanged."""
    from neural_trade.data.scaling import WindowNormalizer
    from neural_trade.models.layers.learnable_indicators import LearnableIndicators

    cfg = Config()
    raw = _block(n=4)
    norm = WindowNormalizer("window_relative", 250.0)
    xn = norm.transform(raw, raw[:, -1])
    got = LearnableIndicators(cfg)([tf.constant(xn), tf.zeros([4, 18])]).numpy()        # the textbook periods
    lines = DI.indicator_lines(raw.astype(float), configured_periods(cfg))
    last, s = raw[:, -1:].astype(float), 250.0
    for i in range(3):
        np.testing.assert_allclose((lines[f"ma_{i}"]["ma"] - last) / s, got[..., i], atol=1e-4)
        for j, k in enumerate(("line", "signal", "hist")):
            np.testing.assert_allclose(lines[f"macd_{i}"][k] / s, got[..., 3 + 4 * i + j], atol=1e-4)
        np.testing.assert_allclose(lines[f"rsi_{i}"]["rsi"], got[..., 15 + i], atol=1e-2)
        for j, k in enumerate(("mid", "upper", "lower")):
            np.testing.assert_allclose((lines[f"bb_{i}"][k] - last) / s, got[..., 18 + 4 * i + j], atol=5e-4)
        np.testing.assert_allclose(lines[f"bb_{i}"]["pct_b"], got[..., 21 + 4 * i], atol=5e-3)


def test_every_family_and_copy_is_drawn_learned_solid_against_textbook_dashed():
    """NT-043 criteria 1-2: on the price of the chosen window, each learned MA and Bollinger line next to the same
    indicator at its configured period, and RSI and MACD panels, told apart by line style and named in the legend."""
    X, app, rows, fig = _fig_on(window=123)
    win = X[123].astype(float)
    learned = DI.indicator_lines(win, app.iloc[123].to_dict())
    textbook = DI.indicator_lines(win, configured_periods(Config()))
    main = {"ma": "ma", "bb": "mid", "rsi": "rsi", "macd": "line"}
    for fam, name in DI.FAMILY_NAME.items():
        for i in range(3):
            keys = _keys(fig, _legend_of(fig, f"{name} #{i}"))
            want_l = f"learned {DI._periods_text(app.iloc[123].to_dict(), fam, i)}"
            want_t = f"textbook {DI._periods_text(configured_periods(Config()), fam, i)}"
            assert set(keys) == {want_l, want_t}, keys                    # the legend names both
            lt, tt = keys[want_l], keys[want_t]
            assert lt.line.dash == DI.LEARNED_DASH == "solid" and tt.line.dash == DI.TEXTBOOK_DASH
            assert lt.line.color == tt.line.color == DI.COPY_COLORS[i]     # colour = copy, as in the period figures
            assert lt.x0 == tt.x0 == -59 and lt.dx == tt.dx == 1           # the same window; bar 0 = its last bar
            np.testing.assert_allclose(lt.y, learned[f"{fam}_{i}"][main[fam]], rtol=1e-6, atol=1e-3)
            np.testing.assert_allclose(tt.y, textbook[f"{fam}_{i}"][main[fam]], rtol=1e-6, atol=1e-3)
    assert keys[want_t].name == "textbook 8/17/9"                          # MACD #2: fast/slow/signal
    # MA and Bollinger are drawn on the window's price
    close = [t for t in fig.data if t.name == "close" and t.legend == _legend_of(fig, "Bollinger #1")]
    assert len(close) == 1 and np.allclose(close[0].y, X[123])


def test_rsi_and_macd_panels_show_learned_against_textbook_on_the_same_window():
    X, app, rows, fig = _fig_on(window=-1)
    win, w = X[-1].astype(float), len(X) - 1
    learned = DI.indicator_lines(win, app.iloc[w].to_dict())["macd_1"]
    textbook = DI.indicator_lines(win, configured_periods(Config()))["macd_1"]
    lid = _legend_of(fig, "MACD #1")
    panel = [t for t in fig.data if t.legend == lid]
    for lines, grp in ((learned, "macd_1-l"), (textbook, "macd_1-t")):
        (bar,) = [t for t in panel if t.legendgroup == grp and t.type == "bar"]
        (sig,) = [t for t in panel if t.legendgroup == grp and (t.name or "").endswith(" signal")]
        np.testing.assert_allclose(bar.y, lines["hist"], atol=1e-3)
        np.testing.assert_allclose(sig.y, lines["signal"], atol=1e-3)
        assert sig.line.color == DI.SIGNAL_COLOR and sig.line.dash == (DI.LEARNED_DASH if grp.endswith("l")
                                                                       else DI.TEXTBOOK_DASH)
        assert bar.x0 == -59 and bar.dx == 1
    hollow = next(t for t in panel if t.type == "bar" and t.legendgroup == "macd_1-t")
    assert hollow.marker.color == "rgba(0,0,0,0)"                                   # textbook: hollow bars
    zero = [sh for sh in fig.layout.shapes if sh.type == "line" and sh.yref == hollow.yaxis and sh.y0 == sh.y1 == 0]
    assert len(zero) == 1                                                           # the MACD zero line
    rsi = next(t for t in fig.data if t.legend == _legend_of(fig, "RSI #2") and t.name.startswith("learned"))
    ya = rsi.yaxis
    levels = {sh.y0 for sh in fig.layout.shapes if sh.type == "line" and sh.yref == ya and sh.y0 == sh.y1}
    assert levels == {30.0, 70.0}
    assert list(fig.layout["yaxis" + ya[1:]].range) == [-3, 103]


def test_period_panels_show_training_from_the_start_and_the_per_window_range():
    """NT-043 criterion 3: how each period moved over training (metrics.jsonl, from its start) against its textbook
    value, and how the applied period varies per window: 5-95%, middle 50%, median, this window, served base."""
    X, app, rows, fig = _fig_on(window=77)
    headings = {_heading(fig.layout[k]) for k in fig.layout if k.startswith("legend")}
    assert PERIOD_HEADINGS <= headings
    lid = _legend_of(fig, "Moving average periods over training")
    panel = [t for t in fig.data if t.legend == lid]
    traj = next(t for t in panel if t.name == "#2")
    assert traj.x[0] == 0 and traj.y[0] == pytest.approx(30.0)                     # the configured start
    assert list(traj.x[1:]) == list(range(1, 21))
    np.testing.assert_allclose(traj.y[1:], [r["period/ma_period_2"] for r in rows], rtol=1e-6)
    tb = next(t for t in panel if t.name == "#2 textbook 30")
    assert list(tb.y) == [30.0, 30.0] and tb.line.dash == DI.TEXTBOOK_DASH and tb.line.color == DI.COPY_COLORS[2]
    a = app["ma_period_2"].to_numpy(float)
    q5, q25, q50, q75, q95 = np.percentile(a, [5, 25, 50, 75, 95])
    ranges = [t for t in panel if t.name == "applied range" and t.line.color == DI.COPY_COLORS[2]]
    assert sorted((t.line.width, *np.round(t.y, 3)) for t in ranges) == [
        (2, *np.round(np.float32([q5, q95]), 3)), (7, *np.round(np.float32([q25, q75]), 3))]
    strip_x = ranges[0].x[0]
    assert strip_x > 20                                                             # right of the last epoch
    for name, want in (("applied median", q50), ("this window", a[77]), ("served base", app.attrs["base"]["ma_period_2"])):
        (m,) = [t for t in panel if t.name == name and t.x[0] == strip_x]
        assert m.y[0] == pytest.approx(want, rel=1e-5), name
    served = [sh for sh in fig.layout.shapes if sh.type == "line" and sh.x0 == 20 and sh.x1 == 20]
    assert len(served) == 6                                                         # one per period panel
    xa = fig.layout["xaxis" + traj.xaxis[1:]]
    assert xa.ticktext[0] == "start" and xa.ticktext[-1] == "windows"


def test_table_gives_learned_against_textbook_and_the_change():
    X, app, rows, fig = _fig_on(window=5)
    tab = DI.discovered_table(app, Config(), metrics=rows, window=5)
    tb, base = configured_periods(Config()), app.attrs["base"]
    assert list(tab.index) == NAMES                                                 # model order, every period
    assert tab["textbook"].to_dict() == tb
    assert tab["learned (served base)"].to_numpy() == pytest.approx([base[c] for c in NAMES])
    assert tab["base vs textbook %"].to_numpy() == pytest.approx([100 * (base[c] / tb[c] - 1) for c in NAMES])
    med = np.median(app[NAMES].to_numpy(float), axis=0)
    assert tab["applied median"].to_numpy() == pytest.approx(med)
    assert tab["median vs textbook %"].to_numpy() == pytest.approx([100 * (m / tb[c] - 1) for m, c in zip(med, NAMES)])
    assert tab["this window"].to_numpy() == pytest.approx(app.iloc[5][NAMES].to_numpy(float))
    traj = np.array([[r[f"period/{c}"] for r in rows] for c in NAMES])
    assert tab["training min"].to_numpy() == pytest.approx(np.minimum(traj.min(axis=1), [tb[c] for c in NAMES]))
    assert tab.attrs["window"] == 5 and tab.attrs["n"] == len(X) and tab.attrs["served_epoch"] == 20
    (table,) = [t for t in fig.data if t.type == "table"]
    cells = table.cells.values
    assert list(cells[0]) == [label(c) for c in NAMES]
    assert list(cells[1]) == [f"{tb[c]:g}" for c in NAMES]
    b0 = base["ma_period_0"]
    assert cells[2][0] == f"{b0:.2f} ({100 * (b0 / 5 - 1):+.1f}%)"                 # learned (change vs textbook)


def test_no_empty_panel_no_horizon_colour_no_dotted_line_and_size_budget_on_a_full_size_block():
    """NT-043 criterion 4 on the reference run's test block size (7,236 windows), with times."""
    n = 7236
    rows = _rows(n=20)
    X = _block(n=n)
    app = _applied_frame(rows, n=n)
    times = pd.date_range("2025-11-05 06:34", periods=n, freq="1min", tz="UTC").to_numpy()
    fig = DI.discovered_indicators(X, Config(), applied=app, metrics=rows, window="typical", times=times)
    assert T.empty_panels(fig) == []
    assert len(fig.to_json()) < 600_000
    headings = {_heading(fig.layout[k]) for k in fig.layout if k.startswith("legend")}
    assert {f"{nm} #{i}" for nm in DI.FAMILY_NAME.values() for i in range(3)} | PERIOD_HEADINGS <= headings
    (table,) = [t for t in fig.data if t.type == "table"]
    assert len(table.cells.values[0]) == 18
    horizon = {T.HORIZON_COLORS[h] for h in H}
    horizon_rgb = {T.rgba(c, 1)[:-2] for c in horizon}                               # 'rgba(r,g,b,' prefixes
    colours = []
    for t in fig.data:
        for part in ("line", "marker"):
            c = getattr(getattr(t, part, None), "color", None) if hasattr(t, part) else None
            colours += list(c) if isinstance(c, (list, tuple, np.ndarray)) else [c]
        colours.append(getattr(t, "fillcolor", None))
        if hasattr(t, "line") and t.line.dash is not None:
            assert t.line.dash != "dot", t.name                                      # dotted means training
    colours = [c for c in colours if isinstance(c, str)]
    assert not set(colours) & horizon
    assert not [c for c in colours if any(c.startswith(p) for p in horizon_rgb)]
    assert all(sh.line.dash != "dot" for sh in fig.layout.shapes)
    assert "ending 2025-11-" in fig.layout.title.text                               # the window's time


def test_window_picks():
    rows = _rows(n=3)
    app = _applied_frame(rows, n=50)
    base = app.attrs["base"]
    app.iloc[17] = [base[c] * 1.9 for c in app.columns]             # stretched most by meta_adjust
    app.iloc[31] = [base[c] * 0.5 for c in app.columns]             # shrunk most
    app.iloc[8] = app.median().to_numpy()                           # the block's medians themselves
    assert DI.pick_window("longest", 50, app) == 17 and DI.pick_window("shortest", 50, app) == 31
    assert DI.pick_window("typical", 50, app) == 8
    assert DI.pick_window("last", 50) == DI.pick_window(None, 50) == DI.pick_window(-1, 50) == 49
    assert DI.pick_window(3, 50) == 3
    for bad in (50, -51):
        with pytest.raises(ValueError, match="outside"):
            DI.pick_window(bad, 50)
    with pytest.raises(ValueError, match="needs the applied periods"):
        DI.pick_window("typical", 50)
    with pytest.raises(ValueError, match="one of"):
        DI.pick_window("middle", 50, app)
    X, app, rows, fig = _fig_on(n=60, window="longest")
    assert f"window #{DI.pick_window('longest', 60, app):,} of 60" in fig.layout.title.text


def test_the_figure_is_registered_in_visualizations():
    """NT-043 criterion 5 (D-002)."""
    from neural_trade.registries.visualizations import Visualizations

    assert "discovered_indicators" in Visualizations.list_names()
    assert Visualizations.get("discovered_indicators") is DI.discovered_indicators
    assert Visualizations.validate_component(DI.discovered_indicators)
    rows = _rows(n=4)
    X = _block(n=30)
    fig = Visualizations.build("discovered_indicators", X, Config(), applied=_applied_frame(rows, n=30), metrics=rows)
    assert T.empty_panels(fig) == [] and "Discovered indicators" in fig.layout.title.text


def test_without_applied_periods_or_metrics_it_still_draws_and_says_so(tmp_path):
    rows = _rows(n=6)
    X = _block(n=40)
    fig = DI.discovered_indicators(X, Config(), metrics=rows)             # no applied: the last epoch's base periods
    assert "no applied periods given: the learned lines use the base periods" in fig.layout.title.text
    assert T.empty_panels(fig) == []
    (lt,) = [t for n_, t in _keys(fig, _legend_of(fig, "Moving average #2")).items() if n_.startswith("learned ")]
    want = DI.indicator_lines(X[-1].astype(float), {"ma_period_2": rows[-1]["period/ma_period_2"]})["ma_2"]["ma"]
    np.testing.assert_allclose(lt.y, want, rtol=1e-6)
    # a run directory: status.json names the served epoch (1-based), whose logged periods are the learned ones
    (tmp_path / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (tmp_path / "status.json").write_text(json.dumps({"weights_epoch": 3}), encoding="utf-8")
    tab = DI.discovered_table(None, Config(), metrics=tmp_path / "metrics.jsonl")
    assert tab.loc["ma_period_2", "learned (served base)"] == pytest.approx(rows[2]["period/ma_period_2"])
    assert tab.attrs["base_source"] == "epoch 3 of metrics.jsonl"
    fig = DI.discovered_indicators(X, Config(), metrics=tmp_path / "metrics.jsonl")
    assert "served weights = epoch 3" in fig.layout.title.text
    # nothing learned at all: the textbook lines, a note, and still every heading and no empty panel
    bare = DI.discovered_indicators(X, Config())
    assert "no learned periods given" in bare.layout.title.text and T.empty_panels(bare) == []
    assert not any((t.name or "").startswith("learned ") for t in bare.data)
    assert set(_keys(bare, _legend_of(bare, "RSI periods over training"))) == {"#0 textbook 9", "#1 textbook 14",
                                                                                "#2 textbook 21"}


def test_learned_base_draws_the_base_periods_and_bad_arguments_are_refused():
    rows = _rows(n=6)
    X = _block(n=40)
    app = _applied_frame(rows, n=40)
    fig = DI.discovered_indicators(X, Config(), applied=app, metrics=rows, learned="base")
    base = app.attrs["base"]
    (name,) = [n_ for n_ in _keys(fig, _legend_of(fig, "RSI #1")) if n_.startswith("learned ")]
    assert name == f"learned {DI._p(base['rsi_period_1'])}"
    assert DI._p(10.04) == "10.0" and DI._p(10.0) == "10" and DI._p(4.071) == "4.07" and DI._p(123.4) == "123"
    lt = _keys(fig, _legend_of(fig, "RSI #1"))[name]
    np.testing.assert_allclose(lt.y, DI.indicator_lines(X[-1].astype(float), base)["rsi_1"]["rsi"], atol=1e-4)
    assert "the base period (meta_adjust = 0)" in fig.layout.title.text
    with pytest.raises(ValueError, match="learned must be"):
        DI.discovered_indicators(X, Config(), learned="median")
    with pytest.raises(ValueError, match="rows for"):
        DI.discovered_indicators(X[:10], Config(), applied=app)
    with pytest.raises(ValueError, match="needs the run's config"):           # NT-403: the layer needs its settings
        DI.discovered_indicators(X, None, applied=app, metrics=rows)


def test_registered_families_are_drawn_and_atr_matches_the_layer(tf):
    """Every registered family is named, and the ATR panel is that family's own channel (meta_adjust = 0).

    Drawing does not touch a layer's weights: textbook lines are a second eager call, not a logit swap.
    """
    from neural_trade.core.config import Config as Full
    from neural_trade.indicators import Indicators, indicator_instances
    from neural_trade.models.layers.learnable_indicators import LearnableIndicators

    cfg = Full()
    L = int(cfg.LOOKBACK)
    rng = np.random.default_rng(2)
    close = 100 + np.cumsum(rng.normal(0, 0.4, L))
    high = close + rng.uniform(0.05, 0.8, L)
    low = close - rng.uniform(0.05, 0.8, L)
    open_ = close + rng.normal(0, 0.05, L)
    volume = rng.uniform(0.2, 2.0, L)
    window = np.stack([open_, high, low, close, volume], axis=-1).astype(np.float32)
    layer = LearnableIndicators(cfg)
    n_logits = sum(len(Indicators.get(name).params) * len(raw) for name, raw in indicator_instances(cfg).items())
    out = layer([tf.constant(window[None]), tf.zeros((1, n_logits))]).numpy()[0]
    before = layer.get_learned_parameters()
    periods = configured_periods(cfg)
    lines = DI.family_lines(window, periods, cfg)
    col = 0
    for name, raw in indicator_instances(cfg).items():
        if name == "atr":
            break
        col += len(Indicators.get(name).channels) * len(raw)
    np.testing.assert_allclose(lines["atr_0"]["atr"], out[:, col], rtol=1e-5, atol=1e-4)
    app = pd.DataFrame([periods])
    app.attrs["base"] = dict(periods)
    app.attrs["block"] = "test"
    fig = DI.discovered_indicators(close[None, :], cfg, applied=app, ohlcv=window[None], window=0)
    assert layer.get_learned_parameters() == before
    headings = {_heading(fig.layout[k]) for k in fig.layout if str(k).startswith("legend")}
    blob = " ".join(headings).casefold()
    for name in Indicators.registry:
        assert name in blob or DI.FAMILY_NAME.get(name, "").casefold() in blob, name
    learned = [t for t in fig.data if t.legend == _legend_of(fig, "ATR #0") and str(t.name).startswith("learned")]
    assert learned
    np.testing.assert_allclose(np.asarray(learned[0].y, float), lines["atr_0"]["atr"], rtol=1e-5, atol=1e-4)
    assert T.empty_panels(fig) == []
    colours = set()
    for t in fig.data:
        for c in (getattr(getattr(t, "line", None), "color", None), getattr(getattr(t, "marker", None), "color", None)):
            colours.update(c if isinstance(c, (list, tuple)) else [c])
        if getattr(getattr(t, "line", None), "dash", None) == "dot":
            raise AssertionError(t.name)
    assert not colours & {T.HORIZON_COLORS[h] for h in H}


def test_a_run_with_the_ratio_floor_is_drawn_with_its_floored_channels_nt369(tf):
    """NT-369: a run with INDICATOR_RATIO_FLOOR on floors RSI, CCI, ADX/DMI, the Stochastic and Williams %R in the
    model input's units. Given the run's target scale, the view runs the model's layer on the window in the model's
    units (NT-403), so its learned lines are the layer's floored channels on that input (meta_adjust 0). Without it,
    the layer runs in quote currency, and the subtitle says that the floor and the soft gates are then not at the
    model's scale. The layer here reads the very input the view builds (NT-403's test holds the view's input to four
    ulps of the model's). On the flat start the floored CCI is the sub-tick noise over the floor, (tp - mean) /
    (0.015 F), so it moves in float32 steps of the input's level / (0.015 F) (CCIFamily): about 0.08 points at the
    level of this window minus its last close. The view's layer reaches CCI #2's alpha from the drawn period, and
    this one from its initial logit; those two roundings may stand an ulp apart, and then the two lines differ by a
    step on a few flat-start bars (CI's Linux, 2026-12-23: one step on 3 of the 60 bars). CCI is held to four such
    steps; floored in quote currency instead, as the view without the target scale draws it, it is more than 10
    points off."""
    from neural_trade.core.config import Config as Full
    from neural_trade.indicators import Indicators, indicator_instances
    from neural_trade.models.layers.learnable_indicators import LearnableIndicators
    from neural_trade.visualization.indicator_channels import model_input, run_normalizer

    cfg = Full(INDICATOR_RATIO_FLOOR=1e-4)
    L, s = int(cfg.LOOKBACK), 250.0                  # s: the target scale, quote currency per input unit
    rng = np.random.default_rng(5)
    step, up, dn = rng.normal(0, 0.15, L), np.abs(rng.normal(0, 0.1, L)), np.abs(rng.normal(0, 0.1, L))
    step[:6] = up[:6] = dn[:6] = 0.0                  # the first six bars do not move
    close = np.cumsum(step)
    x = np.stack([np.r_[close[0], close[:-1]], close + up, close - dn, close, rng.lognormal(0, 0.5, L)], axis=-1)
    x[:, :4] += rng.normal(0, 1e-6, (L, 4))          # sub-tick noise on the flat start
    x = x.astype(np.float32)
    raw = x.copy()
    raw[:, :4] = (x[:, :4].astype(np.float64) * s).astype(np.float32)
    layer = LearnableIndicators(cfg)
    n_logits = sum(len(Indicators.get(n).params) * len(r) for n, r in indicator_instances(cfg).items())
    x_view, units = model_input(raw, cfg, run_normalizer(cfg, target_scale=s)[0])
    assert units.price == s and np.abs(x_view[:, :4] - (x[:, :4] - x[-1, 3])).max() < 1e-5
    out = layer([tf.constant(x_view[None]), tf.zeros((1, n_logits))]).numpy()[0]
    col = {name: k for k, name in enumerate(f"{n}[{i}].{c.name}" for n, r in indicator_instances(cfg).items()
                                            for i in range(len(r)) for c in Indicators.get(n).channels)}
    periods = configured_periods(cfg)
    app = pd.DataFrame([periods])
    app.attrs["base"] = dict(periods)
    app.attrs["block"] = "test"
    fig = DI.discovered_indicators(raw[None, :, 3], cfg, applied=app, ohlcv=raw[None], window=0, target_scale=s)

    def learned(heading, f=fig):
        (t,) = [t for t in f.data if t.legend == _legend_of(f, heading) and str(t.name).startswith("learned")]
        return np.asarray(t.y, float)

    np.testing.assert_allclose(learned("RSI #0"), out[:, col["rsi[0].rsi"]], rtol=1e-3, atol=5e-2)
    cci = out[:, col["cci[2].cci"]]
    step = float(np.spacing(np.float32(np.abs(x_view[:, :4]).max()))) / (0.015 * cfg.INDICATOR_RATIO_FLOOR)
    np.testing.assert_allclose(learned("CCI #2"), cci, rtol=1e-2, atol=4.0 * step)
    unfloored = DI.indicator_lines(raw[:, 3].astype(float), periods)["rsi_0"]["rsi"]
    assert np.abs(unfloored - out[:, col["rsi[0].rsi"]]).max() > 10.0
    bare = DI.discovered_indicators(raw[None, :, 3], cfg, applied=app, ohlcv=raw[None], window=0)
    assert "the soft gates (OBV, MFI, ADX/DMI) and the ratio floor are not at the model's scale" in bare.layout.title.text
    assert "not at the model's scale" not in fig.layout.title.text
    off = float(np.abs(learned("CCI #2", bare) - cci).max())                    # the floor in quote currency
    assert off > 10.0 > 4.0 * step, (off, step)


def test_headings_subtitle_and_table_fit_an_1100_px_output():
    """At 1100 px a panel of the 3-column grid is ~300 px wide. Each panel heading (its title, then its keys on the
    line below; widths as calibrated on Edge renders in _heading_px) fits one panel; each subtitle line fits the
    figure; the table shows every row (a table taller than its domain scrolls, hiding its last rows)."""
    X, app, rows, fig = _fig_on()
    for k in fig.layout:
        if not k.startswith("legend") or k == "legend" or _heading(fig.layout[k]).startswith("The "):
            continue                                                  # the block panel spans the whole width
        lg = fig.layout[k]
        assert lg.title.side == "top", k
        keys_px = sum(36 + 5.0 * len(nm) for nm in _keys(fig, k))
        assert max(5.8 * len(_heading(lg)) + 20, keys_px) < 300, (k, _heading(lg), list(_keys(fig, k)))
    lines = fig.layout.title.text.split("<br>")[1:]
    assert len(lines) == 4 and max(len(re.sub(r"<[^>]+>", "", ln)) for ln in lines) <= 150
    (table,) = [t for t in fig.data if t.type == "table"]
    plot_px = fig.layout.height - fig.layout.margin.t - fig.layout.margin.b
    dom = table.domain.y
    assert (dom[1] - dom[0]) * plot_px >= table.header.height + 18 * table.cells.height


#: Segoe UI (Edge's system-ui on Windows) at the table's fonts, measured per character: the widest of each class in px,
#: for the cells (11.5 px regular) and the header (12 px bold). The sum over a text's characters bounds its width.
_NARROW = frozenset("fijlrt.,:;!|'()[] -")
_WIDE = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ#%&@mw+<=>^~\u25b2")
_CHAR_PX = {False: (4.6, 6.8, 11.0), True: (4.9, 7.4, 12.1)}       # (narrow, any other, wide)
_CELL_PAD = 8.0          # plotly.js pads a table cell by 8 px on either side (traces/table/constants.js, cellPad)
_TABLE_FRAME = 24.0      # the table's frame and scroll-bar gutter inside its domain (an Edge render at 1120 px: 21)


def _text_px(text, bold=False) -> float:
    narrow, other, wide = _CHAR_PX[bold]
    return sum(narrow if ch in _NARROW else wide if ch in _WIDE else other for ch in str(text))


def _wrapped_lines(text, px, bold=False) -> int:
    """How many lines ``text`` takes in a cell ``px`` wide: plotly.js wraps a table cell at its spaces, greedily."""
    room, n, line = px - 2 * _CELL_PAD, 1, ""
    for word in str(text).split(" "):
        assert _text_px(word, bold) <= room, (word, room)          # a word wider than its cell is not wrapped
        trial = f"{line} {word}" if line else word
        if line and _text_px(trial, bold) > room:
            n, line = n + 1, word
        else:
            line = trial
    return n


def test_the_default_table_shows_every_row_at_an_1100_px_output_nt058(tf):
    """The table of the default 14 families (54 rows): at an 1100 px output no indicator label or value wraps in its
    column and no header takes more than its two lines, so the table, sized for one line per row, shows every row.
    Before, the three 'Keltner #k atr_period' labels wrapped to two lines and the table scrolled its last three rows
    (Donchian, the copy whose applied periods pass the window most often) out of the saved figure."""
    from neural_trade.core.config import Config as Full

    cfg = Full()
    L = int(cfg.LOOKBACK)
    rng = np.random.default_rng(2)
    close = 100 + np.cumsum(rng.normal(0, 0.4, L))
    window = np.stack([close + rng.normal(0, 0.05, L), close + rng.uniform(0.05, 0.8, L),
                       close - rng.uniform(0.05, 0.8, L), close, rng.uniform(0.2, 2.0, L)], axis=-1).astype(np.float32)
    periods = configured_periods(cfg)
    app = pd.DataFrame([periods])
    app.attrs["base"] = dict(periods)
    app.attrs["block"] = "test"
    fig = DI.discovered_indicators(close[None, :], cfg, applied=app, ohlcv=window[None], window=0)
    (table,) = [t for t in fig.data if t.type == "table"]
    labels = [str(s) for s in table.cells.values[0]]
    assert len(labels) == len(periods) == 54 and sum("atr_period" in s for s in labels) == 3
    width = (1100 - fig.layout.margin.l - fig.layout.margin.r) * (table.domain.x[1] - table.domain.x[0]) - _TABLE_FRAME
    cw = np.asarray(table.columnwidth, float)
    col_px = width * cw / cw.sum()
    for j, values in enumerate(table.cells.values):
        wraps = {str(s): round(_text_px(s), 1) for s in values if _text_px(s) > col_px[j] - 2 * _CELL_PAD}
        assert not wraps, (f"column {table.header.values[j]!r} ({col_px[j]:.0f} px): these wrap, which makes their "
                           f"rows taller and scrolls the table's last rows out of the figure: {wraps}")
    heads = list(table.header.values)
    heads[5] = "this window #12,345"                  # a five-digit window number, the longest the blocks give
    for j, head in enumerate(heads):
        assert _wrapped_lines(head, col_px[j], bold=True) <= 2, (head, round(col_px[j]))
    plot_px = fig.layout.height - fig.layout.margin.t - fig.layout.margin.b
    dom = table.domain.y
    assert (dom[1] - dom[0]) * plot_px >= table.header.height + len(labels) * table.cells.height


# ------------------------------------------------------------------ NT-403: the view draws what the network computes
_NT403_ROWS = 5_000            # the bundled CSV's first bars: the test block of a 3-fold split
_GATED = ("plus_di", "minus_di", "adx", "mfi", "obv_osc")      # behind the soft gates (indicators/base.SOFT_SIGN_SHARPNESS)
_NOT_WORSE = ("rsi", "cci", "stoch_k", "atr", "ma")            # NT-403: these must not get worse
_LEVELS = {"ma", "bb_mean", "bb_upper", "bb_lower", "kelt_mid", "kelt_upper", "kelt_lower", "vwap", "don_upper",
           "don_lower", "don_mid"}
_CHANGES = {"macd_line", "macd_signal", "macd_hist", "atr"}
_OLD_NAMES = {"macd": {"line": "macd_line", "signal": "macd_signal", "hist": "macd_hist"},
              "bb": {"mid": "bb_mean", "upper": "bb_upper", "lower": "bb_lower", "pct_b": "bb_percent"}}
#: float32 rounding, relative to :func:`_ref`. On one input, the view's layer and the model's differ in batch size (1
#: window against a block) and in how they reach a copy's alpha: the model from its logit plus the window's shift, the
#: view from the reported period, each through the straight-through scaling (x INDICATOR_GRAD_MULT and back). So the two
#: alphas differ in their last bits, about 1e-6 of alpha, and an EWMA moves by at most range(x) |d alpha| / alpha.
_F32_REL = 2e-5
#: Built on soft rolling extrema (indicators/base.soft_rolling_extremum): %K, %D, %R and Donchian. Such an extremum S
#: weighs its window's edge bar by the fraction of the period p = 2 / alpha - 1, and its derivative in p is
#: (x_edge - S) exp(30 d_edge / r) / sum(w): up to the window's range divided by that fraction. Where a window's extreme
#: is the edge bar and the fraction is small, the alphas' last-bit difference above moves these channels by much more
#: than float32 rounding, in the view as in any other run of the model at a period read back from its report (on
#: this test's windows under window_sigma, %K by 1.1e-3 of its range and %D by 1.7e-4: the first draft held every
#: channel to the model's own logits, runs/impl_logs/nt-403/tier0_c54af297.txt). So step 2 holds them to float32
#: rounding at the view's own period logits.
_SOFT = ("stoch_k", "stoch_d", "willr", "don_upper", "don_lower", "don_mid")
#: NT-403's ratio floor "on": the largest Config allows (INDICATOR_RATIO_FLOOR's range is [0, 0.01]; model price
#: units, about $3 at the bundled file's scale, times u under window_sigma). Where it binds on the test's windows:
#: runs/impl_logs/nt-403/channels.txt.
_FLOOR_ON = 0.01
#: the added window: the block's quietest, its first bars' prices moved toward its last close until their distances
#: are ``_QUIET_SHRINK`` of what they were, so these bars move a hundredth as much: the ratio statistics start far
#: below the floor, and the soft gates (sharpness 10 per model price unit) work in their linear range.
_QUIET_BARS, _QUIET_SHRINK = 15, 0.01
_FLOORED = ("rsi", "cci", "plus_di", "minus_di", "adx", "stoch_k", "stoch_d", "willr")   # indicators/base ratio_floor


def _ref(ch, c, close_in):
    """The scale a channel's float32 error is measured against: its largest value on the window, and for a channel
    built from price EWMAs (a level, a change) the window's price range in the same units, which bounds how far a
    last-bit difference of alpha moves an EWMA; MACD's soft cross is tanh(10 x histogram), so 10 times that range."""
    own = float(np.abs(c).max())
    move = float(np.ptp(close_in))
    if ch in _LEVELS or ch in _CHANGES:
        return max(own, move, 1e-6)
    return max(own, 10.0 * move if ch == "macd_cross" else 0.0, 1e-6)


def _model_units(ch, panel, P, last, vol):
    """A panel's values back in the layer's own units, by this test's own map (not the view's): a price level
    ``c * P + last``, a price change ``c * P``, the OBV oscillator ``c * vol``, the rest as they are."""
    panel = np.asarray(panel, float)
    if ch in _LEVELS:
        return (panel - last) / P
    if ch in _CHANGES:
        return panel / P
    return panel / vol if ch == "obv_osc" else panel


def _nt403_case(tf, repo_root, kind, floor, n_windows=4, seed=3):
    """``(config, the run's normaliser, raw windows, their last closes, the drawn window's position, model)``: the
    default network on the first bars of the bundled CSV, its normaliser fit on the training block as
    ``DataProcessor.prepare_datasets`` fits it, and its period logits moved off the textbook values. The windows are
    ``n_windows`` of the test block, its quietest among them, then that quietest once more with a quiet start
    (:data:`_QUIET_BARS`), which the figure draws."""
    import neural_trade.utils.math as mh
    from neural_trade.core.config import Config as Full
    from neural_trade.data.processor import DataProcessor, split_arrays
    from neural_trade.registries.models import Models
    from neural_trade.utils.seeding import seed_everything

    cfg = Full().override(CSV_PATH=str(repo_root / "binance_btcusdt_1min_ccxt.csv"), MAX_SEQUENCE_COUNT=0, N_FOLDS=3,
                          WINDOW_NORMALIZER=kind, INDICATOR_RATIO_FLOOR=floor)
    rows = {"nrows": _NT403_ROWS}
    dp = DataProcessor(cfg)
    dp.prepare_datasets(*dp.load_and_prepare_data(read_csv_kwargs=rows))
    test = split_arrays(cfg, read_csv_kwargs=rows)["test"]
    Xm = test["X_model"]
    ci = list(cfg.INPUT_SERIES).index("close")
    quiet = int(np.argmin(np.ptp(Xm[..., ci], axis=1)))           # the floor and the gates matter most here
    idx = sorted(set(np.linspace(0, len(Xm) - 1, n_windows - 1).round().astype(int).tolist()) | {quiet})
    still, last = Xm[quiet].copy(), float(test["last_close"][quiet])
    prices = [j for j, name in enumerate(cfg.INPUT_SERIES) if name in ("open", "high", "low", "close")]
    still[:_QUIET_BARS, prices] = last + _QUIET_SHRINK * (still[:_QUIET_BARS, prices] - last)
    X, lc = np.concatenate([Xm[idx], still[None]]), np.r_[test["last_close"][idx], last]
    tf.keras.backend.clear_session()
    seed_everything(seed)
    model = Models.build(cfg.MODEL_NAME, cfg)
    rng = np.random.default_rng(seed)
    for var in model.get_layer("learnable_indicators").get_indicator_trainable_variables():   # served-like periods
        p = float(mh.period_from_logit(var).numpy()) * float(np.exp(rng.normal(0.0, 0.35)))
        var.assign(mh.logit_from_period(tf.constant(min(max(p, 2.0), 60.0), tf.float32)))
    return cfg, dp.normalizer, X, lc, len(X) - 1, model


def _at_logits(layer, view_layer, x):
    """The model's own indicator layer on one input ``x`` at the period logits of the view's layer (matched by name;
    meta_adjust 0), as the view runs its copy of the layer; the model layer's logits are restored after."""
    import tensorflow as tf

    def name(v):
        return v.name.split("/")[-1].split(":")[0]

    variables = list(layer.get_indicator_trainable_variables())
    theirs = list(view_layer.get_indicator_trainable_variables())
    assert [name(v) for v in variables] == [name(v) for v in theirs]
    keep = [v.numpy() for v in variables]
    try:
        for v, w in zip(variables, theirs):
            v.assign(w.numpy())
        return layer([tf.constant(x[None]), tf.zeros((1, len(variables)))]).numpy()[0]
    finally:
        for v, value in zip(variables, keep):
            v.assign(value)


def _drawn(fig, fam, i, ch):
    """The y of the learned line the view draws for channel ``ch`` of copy ``i`` of ``fam``."""
    if fam in ("ma", "rsi"):
        lid = _legend_of(fig, f"{DI.FAMILY_NAME[fam]} #{i}")
        (t,) = [t for t in fig.data if getattr(t, "legend", None) == lid and str(t.name).startswith("learned ")]
    else:
        (t,) = [t for t in fig.data if getattr(t, "legendgroup", None) == f"{fam}_{i}-l"
                and f": {ch} %{{y" in (getattr(t, "hovertemplate", None) or "")]
    return np.asarray(t.y, float)


@pytest.mark.data
@pytest.mark.parametrize("floor", [0.0, _FLOOR_ON])
@pytest.mark.parametrize("kind", ["window_relative", "window_sigma"])
def test_the_view_draws_the_models_own_channels_on_real_windows_nt403(tf, repo_root, kind, floor):
    """NT-403 criterion 1. The view drew ADX, +DI, -DI, MFI and OBV by running their families on the raw window, where
    the soft gates (sharpness 10 per model price unit) acted per unit of quote currency. It now runs the model's own
    layer on the window as the model receives it. On real windows of the bundled CSV and on one of them with a quiet
    start (where the ratio floor binds, :data:`_QUIET_BARS`), under both window normalisers and with the floor off and
    on, in three steps:

    1. the input: the window the view gives its layer is the one the model's layer reads, within four float32 ulps
       of the window's largest value (window_sigma: u is computed on one window, not on the batch, so u, 1/u and
       each product x/u may each round apart);
    2. the same input: every channel the view computes, mapped into the panel's units with the model's price unit
       (scale; window_sigma: scale x u) and volume unit, is the model's own layer on that input at the view's period
       logits, within float32 rounding (:data:`_F32_REL` of :func:`_ref`); and at the model's own logits with the
       window's meta_adjust, every channel but those on soft rolling extrema, which are ill-conditioned in the period
       where a window's extreme is the fractional edge bar (:data:`_SOFT`);
    3. end to end, against the model's own forward pass: ADX, +DI, -DI, MFI and OBV within float32 rounding, and RSI,
       CCI, %K, ATR and the moving averages no further from it than the old path drew them. (A ratio of price
       differences, as %K and %R, carries step 1's last-bit input differences up by its window's price span over its
       own range, so step 2 is where all channels are held to float32 rounding.)"""
    from neural_trade.indicators import Indicators, indicator_instances
    from neural_trade.visualization.indicator_channels import WindowIndicators, model_input

    cfg, norm, Xm, lc, quiet, model = _nt403_case(tf, repo_root, kind, floor)
    ci = list(cfg.INPUT_SERIES).index("close")
    X_in = norm.transform(Xm, lc)                                   # the model's input, as prepare_datasets builds it
    layer = model.get_layer("learnable_indicators")
    # Config.override changes a config in place, so the floor-free twin is a copy (the first draft overrode cfg, and
    # from the second window on cfg had no floor: CI run 51203748570)
    bare_cfg = cfg.copy(INDICATOR_RATIO_FLOOR=0.0) if floor else None
    assert layer.ratio_floor == floor == cfg.INDICATOR_RATIO_FLOOR, (layer.ratio_floor, floor, cfg.INDICATOR_RATIO_FLOOR)
    outs = [layer.output, layer.input[0], layer.input[1]]           # its channels, the window it reads, meta_adjust
    if kind == "window_sigma":
        outs.append(model.get_layer("window_sigma_scale").output)
    got = tf.keras.Model(model.inputs, outs)(X_in, training=False)
    chans = np.asarray(got[0].numpy(), float)
    x_model = got[1].numpy()
    meta = got[2].numpy()
    close_in = np.asarray(x_model, float)[..., ci]                  # the close as the layer reads it
    u = np.asarray(got[3].numpy(), float)[:, 0] if kind == "window_sigma" else np.ones(len(Xm))
    app = applied_periods(model, Xm, normalizer=norm, block="test")   # raw windows, normalised as the model saw them
    assert app.attrs["normalizer"]["kind"] == kind
    cols = [(name, i, spec.name) for name, raw in indicator_instances(cfg).items() for i in range(len(raw))
            for spec in Indicators.get(name).channels]
    assert chans.shape[-1] == len(cols) + 1
    after, own, e2e, before, binds, own_q = {}, {}, {}, {}, {}, None
    for k in range(len(Xm)):
        P, last, vol = float(norm.scale) * u[k], float(Xm[k, -1, ci]), float(norm.vol_scale)
        x_view, units = model_input(Xm[k], cfg, normalizer=norm)
        ulps = float(np.abs(x_view - x_model[k]).max()) / float(np.spacing(np.abs(x_model[k]).max()))
        assert ulps <= 4.0, (kind, floor, k, ulps)                                                   # step 1
        assert units.price == pytest.approx(P, rel=1e-6) and units.volume == vol
        same = layer([tf.constant(x_view[None]), tf.constant(meta[k:k + 1])]).numpy()[0]
        periods = app.iloc[k].to_dict()
        win = WindowIndicators(Xm[k], cfg, normalizer=norm)
        view = win.lines(periods)
        at_view = _at_logits(layer, win.layer, x_view)                # the model's layer at the view's periods
        own_q = at_view if k == quiet else own_q
        unit, _ = DI.input_price_unit(cfg, Xm[k, :, ci], target_scale=float(norm.scale))      # the old path
        old = DI.family_lines(Xm[k], periods, cfg, price_unit=unit)
        old.update({key: {_OLD_NAMES.get(key[:-2], {}).get(n, n): v for n, v in d.items()} for key, d in
                    DI.indicator_lines(Xm[k, :, ci].astype(float), periods,
                                       ratio_floor=floor * unit if floor else None).items()})
        bare = WindowIndicators(Xm[k], bare_cfg, normalizer=norm).lines(periods) if floor else None
        for j, (name, i, ch) in enumerate(cols):
            c = chans[k, :, j]
            mag = _ref(ch, c, close_in[k])
            drawn = _model_units(ch, view[f"{name}_{i}"][ch], P, last, vol)
            after[ch] = max(after.get(ch, 0.0), float(np.abs(drawn - same[:, j]).max()) / mag)
            own[ch] = max(own.get(ch, 0.0), float(np.abs(drawn - at_view[:, j]).max()) / mag)
            e2e[ch] = max(e2e.get(ch, 0.0), float(np.abs(drawn - c).max()) / mag)
            if ch in old.get(f"{name}_{i}", {}):
                was = float(np.abs(_model_units(ch, old[f"{name}_{i}"][ch], P, last, vol) - c).max()) / mag
                before[ch] = max(before.get(ch, 0.0), was)
            if bare is not None and ch in _FLOORED:
                off_floor = _model_units(ch, bare[f"{name}_{i}"][ch], P, last, vol)
                binds[ch] = max(binds.get(ch, 0.0), float(np.abs(drawn - off_floor).max()) / mag)
    table = ", ".join(f"{ch} {own[ch]:.1e}/{after[ch]:.1e}/{e2e[ch]:.1e}" for ch in sorted(after))
    off = {ch: e for ch, e in own.items() if not e <= _F32_REL}                                      # step 2
    assert not off, (f"{kind}, ratio floor {floor:g}: on the model's input and at the view's period logits, the view's "
                     f"channels differ from the model's layer by more than float32 rounding ({_F32_REL:g} of _ref): "
                     f"{off}; every channel (view's logits / model's / end to end): {table}")
    off = {ch: e for ch, e in after.items() if ch not in _SOFT and not e <= _F32_REL}
    assert not off, (f"{kind}, ratio floor {floor:g}: on the model's input and at the model's own logits, the view's "
                     f"channels differ from the model's layer by more than float32 rounding: {off}; {table}")
    off = {ch: e2e[ch] for ch in _GATED if not e2e[ch] <= _F32_REL}                                  # step 3
    assert not off, f"{kind}, ratio floor {floor:g}: end to end, the gated channels differ: {off}; {table}"
    worse = {ch: (e2e[ch], before[ch]) for ch in _NOT_WORSE if e2e[ch] > max(before[ch], _F32_REL)}
    assert not worse, f"{kind}, ratio floor {floor:g}: got worse than the old path (new, old): {worse}"
    assert max(before[ch] for ch in _GATED) > 100 * _F32_REL         # the old path's defect, which this test catches
    if floor:                                                        # the floor binds on these windows
        assert max(binds.values()) > 100 * _F32_REL, (kind, floor, binds)

    # the figure draws exactly the view's lines (float32 values), from the normaliser the applied periods record
    fig = DI.discovered_indicators(Xm[..., ci], cfg, applied=app, ohlcv=Xm, window=quiet)
    assert "not at the model's scale" not in fig.layout.title.text
    P, last, vol = float(norm.scale) * u[quiet], float(Xm[quiet, -1, ci]), float(norm.vol_scale)
    for j, (name, i, ch) in enumerate(cols):
        if ch not in _GATED + _NOT_WORSE:
            continue
        y = _drawn(fig, name, i, ch)
        c = own_q[:, j]
        unit_of = P if ch in _LEVELS | _CHANGES else vol if ch == "obv_osc" else 1.0
        slack = 2.0 * float(np.spacing(np.float32(np.abs(y).max()))) / unit_of      # the trace's float32 storage
        err = float(np.abs(_model_units(ch, y, P, last, vol) - c).max())
        assert err <= _F32_REL * _ref(ch, chans[quiet, :, j], close_in[quiet]) + slack, (kind, floor, name, i, ch, err)


def test_every_registered_channel_has_a_unit_and_every_layer_setting_is_listed_nt403():
    """The view maps each channel back by its unit and runs the layer under every setting the layer reads: a new
    family channel, or a new Config field the layer or the families read (a switch that may change the units of their
    input or output, such as NT-136's channel scaling), fails here until indicator_channels lists it."""
    import neural_trade.indicators as ind_pkg
    from neural_trade.indicators import Indicators
    from neural_trade.models.layers import learnable_indicators as li
    from neural_trade.visualization.indicator_channels import CHANNEL_UNITS, LAYER_SETTINGS

    missing = sorted(f"{name}.{spec.name}" for name in Indicators.registry for spec in Indicators.get(name).channels
                     if spec.name not in CHANNEL_UNITS)
    assert not missing, (f"indicator_channels.CHANNEL_UNITS has no unit for {missing}: add each as a price level, a "
                         "price change, a volume flow or unit-free, or the view draws it in the model's units")
    pattern = re.compile(r"getattr\(\s*(?:self\.)?(?:config|cfg)\s*,\s*['\"](\w+)['\"]|(?:self\.)?(?:config|cfg)\.(\w+)")
    sources = [Path(li.__file__)] + sorted(Path(ind_pkg.__file__).parent.glob("*.py"))
    read = set()
    for path in sources:
        for a, b in pattern.findall(path.read_text(encoding="utf-8")):
            name = a or b
            if name not in ("copy", "override", "validate", "get") and not name.startswith("_"):
                read.add(name)
    unlisted = sorted(read - set(LAYER_SETTINGS))
    assert not unlisted, (f"the indicator layer reads Config.{', Config.'.join(unlisted)}, which "
                          "indicator_channels.LAYER_SETTINGS does not list: check whether it changes the units of the "
                          "layer's input or of its channels (then model_input or CHANNEL_UNITS must follow it) and "
                          "list it with what the view does about it")
    stale = sorted(set(LAYER_SETTINGS) - read)
    assert not stale, f"indicator_channels.LAYER_SETTINGS lists {stale}, which the indicator layer no longer reads"


@pytest.mark.parametrize("overrides", [
    {"MACD_PARAM": "ratio"},
    # a bound inside the shifts' reach (+-0.5 in logit): MACD #1's slow 35 passes 40, the 5-bar copies fall below 4
    {"INDICATOR_BOUND_APPLIED": True, "MOMENTUM_CLIP_MIN": 4.0, "MOMENTUM_CLIP_MAX": 40.0},
    {"ADAPTIVE_INDICATORS": False}])
def test_applied_periods_and_the_view_follow_the_layers_switches_nt403(tf, overrides):
    """The applied periods are the layer's own (applied_period_samples): the old copy paired the logits with the names
    by position, which MACD_PARAM 'ratio' breaks, and ignored INDICATOR_BOUND_APPLIED and ADAPTIVE_INDICATORS. The
    view's lines at a window's applied periods are the model's channels on that window, under each switch."""
    from neural_trade.data.scaling import WindowNormalizer
    from neural_trade.indicators import Indicators, indicator_instances
    from neural_trade.visualization.indicator_channels import WindowIndicators

    cfg = Config(**overrides)
    model, meta = _tiny_indicator_model(tf, cfg)
    layer = model.get_layer("learnable_indicators")
    raw = _block(n=64, level=30_000.0)
    norm = WindowNormalizer("window_relative", 250.0)
    Xn = norm.transform(raw, raw[:, -1])
    app = applied_periods(model, Xn)
    samples = layer.applied_period_samples(tf.constant(meta(Xn).numpy()))
    assert list(app.columns) == list(layer.get_learned_parameters()) == list(samples)
    for c in app.columns:
        np.testing.assert_allclose(app[c].to_numpy(), samples[c], rtol=1e-6)
    if "ADAPTIVE_INDICATORS" in overrides:
        assert (app.nunique() == 1).all()                             # no shift: every window gets the base period
    else:
        assert (app.nunique() > 1).any()
    if "INDICATOR_BOUND_APPLIED" in overrides:
        lo, hi = float(cfg.MOMENTUM_CLIP_MIN), float(cfg.momentum_clip_max)
        values = app.to_numpy()
        assert values.max() <= hi * (1 + 1e-5) and values.min() >= lo * (1 - 1e-5)
        assert (values >= hi * (1 - 1e-4)).any() and (values <= lo * (1 + 1e-4)).any()    # the bound bites both ways
    out = model(Xn).numpy()
    ratio = overrides.get("MACD_PARAM") == "ratio"
    cols = [(name, i, spec.name) for name, raw_inst in indicator_instances(cfg).items() for i in range(len(raw_inst))
            for spec in Indicators.get("macd_ratio" if (ratio and name == "macd") else name).channels]
    assert out.shape[-1] == len(cols) + 1
    for k in (0, 17, 63):
        view = WindowIndicators(raw[k], cfg, normalizer=norm).lines(app.iloc[k].to_dict())
        last = float(raw[k, -1])
        for j, (fam, i, ch) in enumerate(cols):
            c = out[k, :, j]
            got = _model_units(ch, view[f"{fam}_{i}"][ch], 250.0, last, 1.0)
            np.testing.assert_allclose(got, c, rtol=0, atol=_F32_REL * _ref(ch, c, Xn[k]),
                                       err_msg=f"{overrides} window {k} {fam} #{i} {ch}")


# ------------------------------------------------------------------ NT-392, NT-394, NT-136: the layer's numerics switches
_NT392_START = 100              # the bundled CSV's bars the three switch tests draw (one real OHLCV window)


def _nt392_case(repo_root, overrides, quiet_volume=False):
    """``(view with the switch, view of the default, their lines at the textbook periods)`` on one real window of the
    bundled CSV, the full default config (OHLCV, every family) without a normaliser: 1 model unit = 1 quote unit, so a
    level is drawn as ``c + last close``. ``quiet_volume`` multiplies the first 20 bars' volume by 1e-4, so the volume
    EWMA starts under NT-394's floor."""
    from neural_trade.visualization.indicator_channels import WindowIndicators

    on, off = _Config(**overrides), _Config()
    cols = list(on.INPUT_SERIES)
    raw = pd.read_csv(repo_root / "binance_btcusdt_1min_ccxt.csv", nrows=_NT392_START + 2 * int(on.LOOKBACK))
    raw = raw[cols].to_numpy(float)[_NT392_START:_NT392_START + int(on.LOOKBACK)].copy()
    if quiet_volume:
        raw[:20, cols.index("volume")] *= 1e-4
    v_on, v_off = WindowIndicators(raw, on), WindowIndicators(raw, off)
    return v_on, v_off, v_on.lines({}, fill=True), v_off.lines({}, fill=True)


def _nt392_reference(view, family, **switches):
    """``compute_reference`` (the families' own maths, no layer) of copy 0 of ``family`` at its configured periods on
    the view's own model input, in the layer's units: the switches are the reference's, not the view's."""
    from neural_trade.indicators import compute_reference

    copy = next(c for c in view.copies if c.name == family and c.index == 0)
    cols = {name: view.x[:, j] for j, name in enumerate(view.config.INPUT_SERIES)}
    out = compute_reference(copy.family, cols["close"], {p.name: float(copy.instance[p.name]) for p in copy.family.params},
                            series={k: v for k, v in cols.items() if k != "close"}, **switches)
    return {spec.name: np.asarray(v, float).reshape(-1) for spec, v in zip(copy.family.channels, out)}


def _layer_units(view, ch, panel):
    """A drawn line back in the layer's units (no normaliser: a level is ``c + last close``, the rest as drawn)."""
    return np.asarray(panel, float) - (view.units.last_close if ch in _LEVELS else 0.0)


@pytest.mark.data
def test_the_view_and_its_twins_draw_the_layers_warm_up_fill_nt392(tf, repo_root):
    """NT-392's ``INDICATOR_WARMUP: fill`` changes what the layer computes on a window's first bars (RSI, CCI and %B
    start from filled states instead of an artificial 0). The view of a run with the fill draws the layer's channel with
    the fill (the families' own maths with ``warmup="fill"``), not the default's; ``family_lines`` and the numpy twin
    ``indicator_lines`` take the setting too. A copy that drops it draws the default's lines and fails here."""
    v_on, v_off, l_on, l_off = _nt392_case(repo_root, {"INDICATOR_WARMUP": "fill"})
    fl_on, fl_off = DI.family_lines(v_on.x, {}, v_on.config), DI.family_lines(v_on.x, {}, v_off.config)
    close = v_on.x[:, list(v_on.config.INPUT_SERIES).index("close")].astype(float)
    per = {k: v for k, v in configured_periods(v_on.config).items() if k in ("rsi_period_0", "bb_period_0")}
    tw_on, tw_off = DI.indicator_lines(close, per, warmup="fill"), DI.indicator_lines(close, per)
    ulp = float(np.spacing(np.float32(np.abs(close).max())))       # one float32 rounding of the layer's prices
    early = slice(1, 12)
    for fam, ch, twin in (("rsi", "rsi", ("rsi_0", "rsi")), ("cci", "cci", None), ("bb", "bb_percent", ("bb_0", "pct_b"))):
        want, default = _nt392_reference(v_on, fam, warmup="fill")[ch], _nt392_reference(v_on, fam)[ch]
        tol = _F32_REL * max(float(np.abs(want).max()), 1e-6)
        assert np.abs(want[early] - default[early]).max() > 1e3 * tol, f"{fam}: the fill moved nothing on these bars"
        np.testing.assert_allclose(_layer_units(v_on, ch, l_on[f"{fam}_0"][ch]), want, rtol=0, atol=tol,
                                   err_msg=f"the view of a run with the fill, {fam} {ch}")
        np.testing.assert_allclose(_layer_units(v_off, ch, l_off[f"{fam}_0"][ch]), default, rtol=0, atol=tol,
                                   err_msg=f"the view of a default run, {fam} {ch}")
        np.testing.assert_allclose(fl_on[f"{fam}_0"][ch], want, rtol=0, atol=tol, err_msg=f"family_lines, {fam} {ch}")
        np.testing.assert_allclose(fl_off[f"{fam}_0"][ch], default, rtol=0, atol=tol)
        for lines, ref, how in ((tw_on, want, "with"), (tw_off, default, "without")) if twin else ():
            atol = 50 * tol                                            # float64 against the layer's float32
            if fam == "bb":   # %B = (x - lower) / (4 std + 1e-8): where the band is the guard alone (bar 0 has no
                # deviation yet, std = 1e-4) one float32 rounding of x - lower moves it by ulp / (4 std); 4 of those
                atol = atol + 4.0 * ulp / (4.0 * lines["bb_0"]["std"] + 1e-8)
            err = np.abs(np.asarray(lines[twin[0]][twin[1]], float) - ref)
            excess = err - np.broadcast_to(atol, err.shape)
            assert excess.max() <= 0.0, (f"indicator_lines {how} the fill, {fam} {ch}: bar {int(excess.argmax())} off "
                                         f"by {float(err[excess.argmax()]):.3g}, allowed {float(err[excess.argmax()] - excess.max()):.3g}")


@pytest.mark.data
def test_the_view_and_family_lines_draw_the_layers_volume_floor_nt394(tf, repo_root):
    """NT-394's ``INDICATOR_VOLUME_FLOOR`` floors the volume EWMA that MFI and VWAP divide by (model-input volume units).
    On a window whose first 20 bars hardly trade the floor binds: the view of a run with it draws the layer's MFI and
    VWAP with the floor, not the default's, and ``family_lines`` places it at ``volume_unit`` (1 on the model input,
    ``None`` drops it)."""
    floor = 0.1
    v_on, v_off, l_on, l_off = _nt392_case(repo_root, {"INDICATOR_VOLUME_FLOOR": floor}, quiet_volume=True)
    # no normaliser here, so the figure's note names the floor that is on (and only the soft gates by default)
    assert v_on.scale_note().endswith("(OBV, MFI, ADX/DMI) and the volume floor are not at the model's scale")
    assert v_off.scale_note().endswith("so the soft gates (OBV, MFI, ADX/DMI) are not at the model's scale")
    fl_on = DI.family_lines(v_on.x, {}, v_on.config)
    fl_none = DI.family_lines(v_on.x, {}, v_on.config, volume_unit=None)
    for fam, ch in (("mfi", "mfi"), ("vwap", "vwap")):
        want, default = _nt392_reference(v_on, fam, volume_floor=floor)[ch], _nt392_reference(v_on, fam)[ch]
        close = v_on.x[:, list(v_on.config.INPUT_SERIES).index("close")]
        tol = _F32_REL * max(float(np.abs(want).max()), float(np.ptp(close)), 1e-6)
        assert np.abs(want[:20] - default[:20]).max() > 1e3 * tol, f"{fam}: the floor does not bind on these bars"
        np.testing.assert_allclose(_layer_units(v_on, ch, l_on[f"{fam}_0"][ch]), want, rtol=0, atol=tol,
                                   err_msg=f"the view of a run with the floor, {fam} {ch}")
        np.testing.assert_allclose(_layer_units(v_off, ch, l_off[f"{fam}_0"][ch]), default, rtol=0, atol=tol,
                                   err_msg=f"the view of a default run, {fam} {ch}")
        np.testing.assert_allclose(fl_on[f"{fam}_0"][ch], want, rtol=0, atol=tol, err_msg=f"family_lines, {fam} {ch}")
        np.testing.assert_allclose(fl_none[f"{fam}_0"][ch], default, rtol=0, atol=tol)


def test_the_view_draws_each_channel_in_its_own_unit_under_the_layers_normalisation_nt136(tf, repo_root):
    """NT-136's ``INDICATOR_NORMALIZE`` makes the layer output ``(x - center) / scale`` per channel (the read-out
    differs from the default's for every channel declared off (0, 1)), and the view maps it back by
    ``channel_affine``: a run with the switch is drawn in the channels' own units, equal to the default's lines at the
    same periods. A view that drops the map draws RSI in [-1, 1] and fails here."""
    from neural_trade.indicators import channel_affine

    v_on, v_off, l_on, l_off = _nt392_case(repo_root, {"INDICATOR_NORMALIZE": True})
    out_on = v_on.layer([v_on._x, v_on._meta]).numpy()[0]           # the layers at the textbook logits
    out_off = v_off.layer([v_off._x, v_off._meta]).numpy()[0]
    k, moved = 0, set()
    for copy in v_on.copies:
        for spec in copy.family.channels:
            center, scale = channel_affine(spec)
            off = out_off[:, k]
            np.testing.assert_allclose(out_on[:, k], (off - center) / scale, rtol=0,
                                       atol=_F32_REL * max(float(np.abs(off).max()) / scale, 1e-6),
                                       err_msg=f"the read-out of {copy.name} #{copy.index} {spec.name}")
            if (center, scale) != (0.0, 1.0):
                moved.add(spec.name)
            want = l_off[f"{copy.name}_{copy.index}"][spec.name]
            ref = max(float(np.abs(_layer_units(v_off, spec.name, want)).max()), 1e-6)
            np.testing.assert_allclose(l_on[f"{copy.name}_{copy.index}"][spec.name], want, rtol=0, atol=_F32_REL * ref,
                                       err_msg=f"the view of {copy.name} #{copy.index} {spec.name}")
            k += 1
    assert {"rsi", "cci", "bb_percent", "mfi", "obv_osc", "adx"} <= moved, sorted(moved)


# ------------------------------------------------------------------ NT-058: applied beyond the window; the RSI's EWMA
def test_copies_applied_beyond_the_window_are_flagged_with_their_share_nt058():
    """NT-058 criteria 1-2. Every table and figure that shows applied periods gives each copy the share of windows
    whose applied period is longer than the window (its EWMA has not warmed up by the window's last bar there), flags
    the copy with a triangle in the status colour on the window's length, and names the RSI's smoothing (an EWMA with
    alpha 2/(p+1), not Wilder's 1/p) wherever an RSI period is shown."""
    from neural_trade.visualization import indicator_evolution as IE

    rows = _rows(drift={"macd_1_slow": 0.02})                 # 35 -> 49 bars: part of its applied periods pass 60
    app = _applied_frame(rows)
    share = {c: 100.0 * float(np.mean(app[c].to_numpy(float) > 60)) for c in app.columns}
    flagged = {c for c, s in share.items() if s > 0}
    assert "macd_1_slow" in flagged and 0 < share["macd_1_slow"] < 100 and "ma_period_0" not in flagged

    def marks(fig):
        out = [t for t in fig.data if t.name == "applied > window"]
        assert all(t.marker.symbol == "triangle-up" and t.marker.color == T.WARNING for t in out)   # colour + shape
        return out

    def keyed(fig):
        return any(t.name == "applied > the 60-bar window in some windows" for t in fig.data)

    s = indicator_summary(rows, Config(), applied=app)
    assert s["applied > lookback, % of windows"].to_dict() == pytest.approx(share)
    assert {c for c in s.index if s.loc[c, "beyond window"] == IE.BEYOND_MARK} == flagged
    assert set(s.loc[sorted(set(s.index) - flagged), "beyond window"]) == {""}
    assert IE.beyond_text(share["macd_1_slow"]) == f"{IE.share_text(share['macd_1_slow'])} {IE.BEYOND_MARK}"
    assert (IE.beyond_text(0.0), IE.share_text(0.2), IE.share_text(99.8), IE.share_text(float("nan"))) == (
        "0%", "under 1%", "over 99%", "n/a")
    # a positive share never reads 0% or 100% (format rounds a half to the even digit: 0.5 -> '0', 99.5 -> '100')
    assert (IE.share_text(0.5), IE.share_text(0.51), IE.share_text(99.5), IE.share_text(100.0)) == (
        "under 1%", "1%", "over 99%", "100%")
    assert IE.beyond_text(0.5) == f"under 1% {IE.BEYOND_MARK}"

    # the 3x2 evolution figure: a triangle on the window line in the MACD panel's strip, the share in its hover
    fig = indicator_evolution(rows, Config(), applied=app)
    (m,) = marks(fig)
    assert set(m.y) == {60.0} and m.xaxis == fig.get_subplot(1, 2).xaxis.plotly_name.replace("axis", "")
    assert f"MACD #1 slow in {IE.share_text(share['macd_1_slow'])}" in m.text[0]
    assert keyed(fig) and IE.RSI_NOTE in fig.layout.title.text
    assert f"{IE.BEYOND_MARK} = applied longer than the 60-bar window" in fig.layout.title.text
    # every family's periods: one triangle per flagged copy
    fam = indicator_family_periods(rows, Config(), applied=app)
    assert len(marks(fam)) == len(flagged) and all(set(t.y) == {60.0} for t in marks(fam))
    assert IE.RSI_NOTE in fam.layout.title.text and IE.BEYOND_MARK in fam.layout.title.text
    last = max(int(r["epoch"]) for r in rows) + 1        # the figures number epochs from 1 (metrics log them from 0)
    for name in fam.layout:
        ax = fam.layout[name]
        if str(name).startswith("xaxis"):        # epoch ticks stop at the last epoch; the strip is labelled, not numbered
            assert list(ax.ticktext)[-1] == "applied" and max(ax.tickvals[:-1]) <= last < ax.tickvals[-1], name
        elif str(name).startswith("yaxis"):      # explicit log ticks inside the range, the window's 60 within it
            lo, hi = 10 ** ax.range[0], 10 ** ax.range[1]
            assert len(ax.tickvals) >= 2 and lo <= min(ax.tickvals) and max(ax.tickvals) <= hi, name
    for m in marks(fam):
        ax = fam.layout["yaxis" + (m.yaxis or "y")[1:]]
        assert 10 ** ax.range[0] < 60.0 < 10 ** ax.range[1]
    # the applied periods' own figure: a triangle on the lookback line in each flagged row
    g = indicator_applied_periods(app, Config())
    (m,) = [t for t in g.data if t.name == "applied > the 60-bar window in some windows"]
    assert set(m.y) == {IE.row_label(c) for c in flagged} and set(m.x) == {60.0}
    assert m.marker.symbol == "triangle-up" and m.marker.color == T.WARNING and IE.RSI_NOTE in g.layout.title.text
    # the discovered indicators: their table and the period panels
    tab = DI.discovered_table(app, Config(), metrics=rows, window=5)
    assert tab["applied > lookback, % of windows"].to_dict() == pytest.approx(share)
    assert {c for c in tab.index if tab.loc[c, "beyond window"] == IE.BEYOND_MARK} == flagged
    assert IE.BEYOND_MARK in tab.attrs["caption"]
    fig = DI.discovered_indicators(_block(n=len(app)), Config(), applied=app, metrics=rows, window=5)
    lid = _legend_of(fig, "MACD slow periods over training")
    assert len(marks(fig)) == len(flagged) and [set(t.y) for t in marks(fig) if t.legend == lid] == [{60.0}]
    assert keyed(fig) and IE.RSI_NOTE in fig.layout.title.text
    (table,) = [t for t in fig.data if t.type == "table"]
    col = list(table.header.values).index("applied > window (60 bars)")
    cells = dict(zip(table.cells.values[0], table.cells.values[col]))
    assert cells["MACD #1 slow"] == IE.beyond_text(share["macd_1_slow"]) and cells["MA #0"] == "0%"


def _heads_clear(fig, name):
    """The first panels' headings against the figure's subtitle and its figure-wide keys, at the notebook's width."""
    from tests._viz_layout import legend_boxes, overlaps, title_box, too_close

    boxes = legend_boxes(fig, 1520)
    wide = [b for b in boxes if b.text.startswith("[legend] ")]
    heads = [b for b in boxes if b not in wide]
    assert heads and not too_close(heads, [title_box(fig, 1520)] + wide), name
    assert not overlaps(boxes), name


def test_the_first_panels_headings_keep_clear_of_the_subtitle_and_the_figure_wide_keys():
    """A panel heading is two lines high, a title over its keys (T.panel_legend, NT-023). In notebook 07's executed
    figures (2026-12-23) the every-family figure drew the first heading over its third subtitle line, and the other
    two drew it against the figure-wide keys."""
    rows = _rows(drift={"macd_1_slow": 0.02})
    app = _applied_frame(rows)
    figures = {
        "every family, three subtitle lines": indicator_family_periods(rows, Config(), applied=app),
        "every family, one subtitle line": indicator_family_periods(
            [{k: v for k, v in r.items() if "rsi" not in k} for r in rows], Config()),
        "the 3x2 figure": indicator_evolution(rows, Config(), applied=app),
    }
    lines = {k: f.layout.title.text.count("<br>") for k, f in figures.items()}
    assert lines["every family, three subtitle lines"] == 3 and lines["every family, one subtitle line"] == 1
    for name, fig in figures.items():
        _heads_clear(fig, name)


@pytest.mark.tf
def test_the_discovered_figures_first_heading_keeps_clear_of_the_figure_wide_keys():
    """The same for the discovered indicators, whose lines the model's own layers compute."""
    rows = _rows(drift={"macd_1_slow": 0.02})
    app = _applied_frame(rows)
    _heads_clear(DI.discovered_indicators(_block(n=len(app)), Config(), applied=app, metrics=rows, window=5),
                 "discovered")
