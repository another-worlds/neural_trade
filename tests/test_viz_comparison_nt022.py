"""NT-022: the run comparison (headings that fit, a noise-sized fallback axis, honest legend names and
headings) and the calibration explorer's saved-pipeline target."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from neural_trade.visualization import stats as S
from neural_trade.visualization import theme as T

# ablation-style ids: long labels, which leave the narrowest panels (the notebook-05 VAC_OVERFLOW glob)
LONG = [f"20260923T19{i:02d}37Z-6dec27a-53cbe6af-{arm}-LAMBDA_VAC_OVERFLOW__s{s}__P{p}"
        for i, (arm, s, p) in enumerate((a, s, p) for a in ("only", "without") for s in (0, 1, 2) for p in (1, 2))]
METRICS = ["h0/direction/auc", "h1/direction/auc", "h2/direction/auc", "h1/direction/mcc",
           "h1/variance/corr_var_err2_spearman", "h1/variance/coverage90", "h1/delta/ev", "backtest/sharpe_net"]


def _df(ids, metrics, seed=0):
    rng = np.random.default_rng(seed)
    base = {"auc": 0.5, "mcc": 0.0, "corr_var_err2_spearman": 0.1, "coverage90": 0.9, "ev": 0.0, "sharpe_net": 0.0}
    return pd.DataFrame({m: base[m.split("/")[-1]] + rng.normal(0, 0.003, len(ids)) for m in metrics}, index=ids)


def _heads(fig):
    """Each subplot heading's lines, tags stripped, with its x and y position."""
    out = []
    for a in fig.layout.annotations:
        if a.text and a.text.startswith("<b>"):
            lines = [re.sub(r"<[^>]+>", "", x) for x in a.text.split("<br>")]
            out.append((a.x, a.y, lines))
    return out


def test_headings_fit_their_panels_at_900_px_with_long_run_labels(tmp_path, monkeypatch):
    """NT-022 (1): with long run labels the figure takes fewer columns, so no heading line is wider than its
    panel at 900 px (bold 12 px at 7.4 px per character, the 11 px line at 6.1), and neighbouring headings of
    one row never overlap."""
    from neural_trade.visualization.comparison import runs_comparison_figure

    monkeypatch.chdir(tmp_path)
    fig = runs_comparison_figure(_df(LONG, METRICS), METRICS)
    label_px = 1.1 * 6.2 * max(len(t) for t in fig.layout.yaxis.ticktext)
    plot_px = 900 - (fig.layout.margin.l or 0) - (fig.layout.margin.r or 0) - label_px
    doms = sorted({tuple(fig.layout[k].domain) for k in fig.layout if k.startswith("xaxis")})
    heads = _heads(fig)
    assert heads
    for x, _, lines in heads:
        dom = next(d for d in doms if d[0] - 1e-6 <= x <= d[1] + 1e-6)
        panel = (dom[1] - dom[0]) * plot_px
        for i, line in enumerate(lines):
            assert len(line) * (7.4 if i == 0 else 6.1) <= panel + 1, (line, panel)
    by_row = {}
    for x, y, lines in heads:
        by_row.setdefault(round(y, 4), []).append((x, max(len(s) * 7.4 for s in lines)))
    for row in by_row.values():
        row.sort()
        for (xa, wa), (xb, wb) in zip(row, row[1:]):
            assert (xb - xa) * plot_px >= (wa + wb) / 2, row


def test_the_old_three_column_layout_would_not_fit():
    """The check above is not vacuous: three columns at these labels leave a panel narrower than the
    'corr_var_err2_spearman' heading."""
    label_px = 1.1 * 6.2 * len("09-23 19:11 6dec27a without-LAMBDA_VAC_OVERFLOW s2 P2")
    panel3 = (900 - label_px - 30) * (1 - 0.1) / 3
    assert len("variance/corr_var_err2_spearman") * 7.4 > panel3


def test_without_intervals_the_axis_spans_the_typical_noise(tmp_path, monkeypatch):
    """NT-022 (2): no report, so no interval: the AUC panel spans at least 0.5 +/- 0.06 and the MCC panel
    0 +/- 0.10 (the typical 95% half-widths at ~380 effective samples, from the project's own functions), and
    the subtitle says so."""
    from neural_trade.visualization.comparison import TYPICAL_HALF_95, TYPICAL_N_EFF, runs_comparison_figure

    ne = TYPICAL_N_EFF
    lo, hi = S.auc_ci(0.5, ne // 2, ne - ne // 2)
    assert abs(TYPICAL_HALF_95["auc"] - (hi - lo) / 2) <= 0.01
    assert abs(TYPICAL_HALF_95["mcc"] - S.corr_null_r(ne)) <= 0.01
    monkeypatch.chdir(tmp_path)
    ms = ["h1/direction/auc", "h1/direction/mcc"]
    fig = runs_comparison_figure(_df(LONG[:3], ms), ms)
    a, m = fig.layout.xaxis.range, fig.layout.xaxis2.range
    assert a[0] <= 0.44 and a[1] >= 0.56, a
    assert m[0] <= -0.10 and m[1] >= 0.10, m
    text = fig.layout.title.text
    assert "typical 95% half-width" in text and f"~{TYPICAL_N_EFF} effective samples" in text


def test_a_non_horizon_series_is_named_by_its_metric(tmp_path, monkeypatch):
    """NT-022 (3): the legend never says 'value'."""
    from neural_trade.visualization.comparison import runs_comparison_figure

    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame({"backtest/sharpe_net": [0.4, -0.2], "h1/direction/auc": [0.51, 0.49]}, index=LONG[:2])
    fig = runs_comparison_figure(df)
    names = {t.name for t in fig.data if t.mode == "markers"}
    assert "backtest/sharpe_net" in names and "value" not in names


def test_headings_promise_a_dashed_line_only_where_one_is_drawn(tmp_path, monkeypatch):
    """NT-022 (4): 'dashed: 0.5 (chance)' on the drawn AUC panel; no 'dashed' on an empty panel."""
    from neural_trade.visualization.comparison import runs_comparison_figure

    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame({"h1/direction/auc": [0.51, 0.49], "h1/direction/mcc": [np.nan, np.nan]}, index=LONG[:2])
    fig = runs_comparison_figure(df)
    heads = {lines[0]: " ".join(lines[1:]) for _, _, lines in _heads(fig)}
    auc = next(v for k, v in heads.items() if "auc" in k)
    mcc = next(v for k, v in heads.items() if "mcc" in k)
    assert "dashed: 0.5 (chance)" in auc
    assert "dashed" not in mcc
    lines = [s for s in fig.layout.shapes if s.type == "line" and s.x0 == s.x1]
    assert len(lines) == 1 and lines[0].line.dash == T.REF_DASH


def test_the_saved_pipeline_gets_its_own_target_line():
    """NT-022 (5): a refit at 0.70 against a saved pipeline built for 0.90: both targets drawn, the saved
    one dash-dotted (REF2_DASH) in both panels that carry a target, and inside the y range."""
    from neural_trade.visualization.calibration_plots import coverage_over_time_figure

    rng = np.random.default_rng(5)
    y = rng.normal(size=3000)
    fig = coverage_over_time_figure(y, y * 0 - 1, y * 0 + 1, window=300, target=0.7, horizon="h1",
                                    saved=(y * 0 - 2, y * 0 + 2), saved_target=0.9)
    own = [t for t in fig.data if t.name == "saved pipeline's target 0.90"]
    assert len(own) == 2 and all(t.line.dash == T.REF2_DASH and t.line.color == T.NEUTRAL for t in own)
    assert all(np.allclose(t.y, 0.9) for t in own)
    tgt = [t for t in fig.data if t.name == "target 0.70"]
    assert tgt and all(t.line.dash == T.REF_DASH for t in tgt)
    lo, hi = fig.layout.yaxis.range
    assert lo < 0.7 and hi > 0.9
    same = coverage_over_time_figure(y, y * 0 - 1, y * 0 + 1, window=300, target=0.9, horizon="h1",
                                     saved=(y * 0 - 2, y * 0 + 2), saved_target=0.9)
    assert not [t for t in same.data if (t.name or "").startswith("saved pipeline's target")]


def _d3(fmt: str, v: float) -> str:
    """What d3-format prints for the precision formats this package uses ('.N~f', '.Nf', '.N~r', '.Nr', '.N~g')."""
    m = re.fullmatch(r"[>+]*\.(\d+)(~?)([frg])", fmt)
    assert m, f"tick format {fmt!r} is not one this check knows"
    p, trim, kind = int(m.group(1)), m.group(2), m.group(3)
    if kind == "f":
        s = f"{v:.{p}f}"
        if trim and "." in s:
            s = s.rstrip("0").rstrip(".")
        return "0" if s in ("-0", "0", "") else s
    # 'r' and 'g': significant digits, so a drift keeps its digits ('r' prints them in fixed notation)
    return f"{v:.{p}g}"


def test_no_tick_format_prints_a_float_drift_at_zero(tmp_path, monkeypatch):
    """Notebook 05 (the run comparison): the MCC panel's zero tick printed as -0.0000000000000000222 with
    '.3~r' (a 0.05 tick step's drift), and Plotly rotated that panel's labels into the heading below. Every tick
    format of the figure prints a drift of 1e-17 as 0, and still reads AUC 0.45, explained variance -0.015 and
    CRPSS 0.025."""
    from neural_trade.visualization.comparison import runs_comparison_figure

    monkeypatch.chdir(tmp_path)
    fig = runs_comparison_figure(_df(LONG[:4], METRICS), METRICS)
    fmts = {fig.layout[k].tickformat for k in fig.layout if k.startswith("xaxis") and fig.layout[k].tickformat}
    assert fmts
    for fmt in fmts:
        assert _d3(fmt, -2.22e-17) == "0" and _d3(fmt, 1e-17) == "0", fmt
        assert (_d3(fmt, 0.45), _d3(fmt, -0.015), _d3(fmt, 0.025)) == ("0.45", "-0.015", "0.025"), fmt
    assert _d3(".3~r", -2.22e-17) != "0"                 # the old format fails this check
