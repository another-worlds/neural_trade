"""NT-021: the trading figures - legend headings that fit, level labels that never collide, the calibrated
P(up) title, TP1, the confidence name, the 'sign right' interval, the gross dash, a single trade.

The label check is a computation on the drawn boxes (the text traces' anchors and positions, the trade
markers' sizes, the price axis' fixed range and the layout), written here independently of the figure code,
so it fails when two drawn boxes intersect.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neural_trade.visualization import theme as T

FIXTURE = Path(__file__).parent / "data" / "nt021_liberal_6850_6870.json"


def _other(viz_backtest, name, params=None):
    from neural_trade.strategy import backtest, build_backtest_config, build_strategy

    res, bars, sig, _ = viz_backtest
    strat = build_strategy(name, params, calibration=sig)
    cfg = build_backtest_config({"random_seeds": 0, "fee_bps": 10.0, "half_spread_bps": 1.0, "slippage_bps": 2.0})
    return backtest(sig, bars, strat, cfg), bars, sig, strat


# ------------------------------------------------------------------ geometry of the drawn figure
def _px_layout(fig, width):
    """(to_px(x, y), plot width, price panel box) for the price panel of a figure drawn ``width`` px wide."""
    m = fig.layout.margin
    ml, r, t, b = (m.l if m.l is not None else 64), m.r, m.t, (m.b if m.b is not None else 48)
    plot_w, plot_h = width - ml - r, fig.layout.height - t - b
    x0, x1 = fig.layout.xaxis.range
    y0, y1 = fig.layout.yaxis.range
    d0, d1 = fig.layout.yaxis.domain
    top, ph = (1 - d1) * plot_h, (d1 - d0) * plot_h

    def to_px(x, y):
        return (x - x0) / (x1 - x0) * plot_w, top + (y1 - y) / (y1 - y0) * ph

    return to_px, plot_w, (0.0, top, plot_w, top + ph)


def _text_box(px, py, text, pos, size):
    w, h = 0.6 * size * len(text) + 2, 1.25 * size   # a little under the figure's estimate: only true overlaps count
    vert, horiz = pos.split()
    x0 = px + 2 if horiz == "right" else px - 2 - w
    y0 = py + 2 if vert == "bottom" else py - 2 - h
    return (x0, y0, x0 + w, y0 + h)


def _hits(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def drawn_label_collisions(fig, width=900):
    """Pairs (label, label-or-marker) whose drawn boxes intersect on the price panel at ``width`` px."""
    to_px, _, _ = _px_layout(fig, width)
    labels, marks = [], []
    for t in fig.data:
        if (t.yaxis or "y") != "y":
            continue
        if t.mode == "text" and (t.name or "").endswith("level label"):
            pos = t.textposition if isinstance(t.textposition, (list, tuple)) else [t.textposition] * len(t.x)
            for x, y, s, p in zip(t.x, t.y, t.text, pos):
                labels.append((f"{s}@{x}", _text_box(*to_px(x, y), s, p, t.textfont.size)))
        elif t.mode == "markers" and t.x is not None:
            r = t.marker.size / 2
            for x, y in zip(t.x, t.y):
                px, py = to_px(x, y)
                marks.append((f"{t.name}@{x}", (px - r, py - r, px + r, py + r)))
    out = []
    for i, (na, a) in enumerate(labels):
        out += [(na, nb) for nb, b in labels[i + 1:] if _hits(a, b)]
        out += [(na, nb) for nb, b in marks if _hits(a, b)]
    return out


def _fixture_result():
    """The liberal strategy's trades around bars 6850-6870 of the reference run behind notebooks 02 / 03
    (run 20261202T122410Z-55554c6f-dirty-09778eb4, test block), with its bars; the arrays outside the stored
    stretch are padded (flat equity, no bars), which no figure of that window reads."""
    from neural_trade.strategy import Bars
    from neural_trade.strategy.trades import Trade

    d = json.loads(FIXTURE.read_text(encoding="utf-8"))
    n, a = d["n_bars"], d["bars_from"]

    def pad(vals, size):                       # the stored stretch, its edge values repeated outside it
        v = np.asarray(vals, float)
        out = np.empty(size)
        out[:a], out[a:a + len(v)], out[a + len(v):] = v[0], v, v[-1]
        return out

    bars = Bars(*(pad(d["bars"][k], n) for k in ("open", "high", "low", "close")))
    trades = [Trade(**t) for t in d["trades"]]
    res = SimpleNamespace(position=pad(d["position"], n), equity=pad(d["equity"], n + 1),
                          equity_gross=pad(d["equity_gross"], n + 1), trades=trades, decisions=d["decisions"],
                          strategy="liberal", summary=d["summary"],
                          config=SimpleNamespace(**d["config"]))
    return res, bars, d


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture not built")
@pytest.mark.parametrize("width", (900, 1000, 1300))
def test_level_labels_never_cover_a_label_or_a_marker_on_the_reference_run(width):
    """NT-021 (2): the liberal bars 6850-6870 of the reference run, where trades cluster: no drawn label box
    intersects another label or a trade marker, at 900, 1000 and 1300 px; every label left out is counted."""
    from neural_trade.visualization.trading_dashboard import trading_dashboard_figure

    res, bars, d = _fixture_result()
    fig = trading_dashboard_figure(res, bars, None, None, start=d["window"][0], end=d["window"][1])
    assert fig.layout.yaxis.autorange is False                     # a fixed price axis: the boxes are exact
    assert drawn_label_collisions(fig, width) == []
    labels = [t for t in fig.data if (t.name or "").endswith("level label")]
    assert labels, "the window carries several level kinds: some labels are drawn"


def test_the_collision_check_fails_on_overlapping_labels():
    """The check is not vacuous: two labels at the same anchor, or a label on a marker, are reported."""
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[10, 10], y=[100.0, 100.0], mode="text", text=["TP", "stop"],
                             textposition=["bottom right", "bottom right"], name="x level label",
                             textfont=dict(size=9)))
    fig.add_trace(go.Scatter(x=[30], y=[100.0], mode="markers", marker=dict(size=11), name="long entry"))
    fig.add_trace(go.Scatter(x=[30], y=[100.0], mode="text", text=["TP1"], textposition=["top left"],
                             name="y level label", textfont=dict(size=9)))
    fig.update_layout(height=600, margin=dict(l=64, r=144, t=100, b=48), xaxis=dict(range=[0, 40]),
                      yaxis=dict(range=[90, 110], domain=[0.5, 1.0]))
    hits = drawn_label_collisions(fig, 900)
    assert ("TP@10", "stop@10") in hits and ("TP1@30", "long entry@30") in hits


def test_level_labels_on_clustered_synthetic_trades_do_not_collide(viz_backtest):
    """Every short window of a strategy with TP, TP1 and stop levels: no drawn label box collides."""
    from neural_trade.visualization.trading_dashboard import trading_dashboard_figure

    res, bars, sig, strat = _other(viz_backtest, "liberal")
    assert any("tp1_offset" in t.info for t in res.trades)
    checked = 0
    for t0 in res.trades[::max(1, len(res.trades) // 8)][:8]:
        lo, hi = max(0, t0.entry_bar - 15), min(len(bars), t0.entry_bar + 15)
        fig = trading_dashboard_figure(res, bars, sig, strat, start=lo, end=hi)
        for w in (900, 1000):
            assert drawn_label_collisions(fig, w) == [], (lo, hi, w)
        checked += 1
    assert checked


# ------------------------------------------------------------------ legends
def test_every_panel_heading_and_its_keys_fit_a_1000_px_figure(viz_backtest):
    """NT-021 (1): the title sits on its own line above the keys (side='top'), the keys of every panel fit one
    row of a 1000 px figure (~6 px per character of the 10 px key font plus the 30 px swatch and gaps), and the
    gap between panels holds the heading's two lines. Checked on the whole block (the long-view band key) and
    on a detail window."""
    for kw in ({}, dict(start=100, end=400)):
        fig = _other_fig(viz_backtest, **kw)
        plot_w = 1000 - 64 - fig.layout.margin.r
        plot_h = fig.layout.height - fig.layout.margin.t - 48
        doms = sorted((fig.layout[k].domain for k in fig.layout if k.startswith("yaxis")), key=lambda d: -d[1])
        gaps = [(a[0] - b[1]) * plot_h for a, b in zip(doms, doms[1:])]
        assert min(gaps) >= 2 * 19, gaps                            # a 12 px title line and a 10 px key row
        for name in [k for k in fig.layout if k.startswith("legend")]:
            leg = fig.layout[name]
            assert leg.title.side == "top"
            title = re.sub(r"<[^>]+>", "", leg.title.text)
            assert 7.4 * len(title) <= plot_w, title
            keys = [t.name for t in fig.data if (t.legend or "legend") == name and t.showlegend is not False]
            assert sum(6.0 * len(k) + 40 for k in keys) <= plot_w, (title, keys)


def _other_fig(viz_backtest, **kw):
    from neural_trade.visualization.trading_dashboard import trading_dashboard_figure

    res, bars, sig, strat = viz_backtest
    return trading_dashboard_figure(res, bars, sig, strat, **kw)


def test_the_pup_title_says_whether_it_is_calibrated(viz_backtest):
    """NT-021 (3)."""
    def heading(**kw):
        return re.sub(r"<[^>]+>", "", _other_fig(viz_backtest, start=100, end=400, **kw).layout.legend2.title.text)

    assert heading(calibrated=True).startswith("Calibrated P(up): h0-h2")
    assert heading(calibrated=False).startswith("Raw P(up): h0-h2")
    assert heading().startswith("P(up): h0-h2")


def test_tp1_is_in_the_entry_hover_and_drawn_as_a_level(viz_backtest):
    """NT-021 (4): TP1 = entry +/- info['tp1_offset'] (liberal, enhanced_multi_horizon)."""
    from neural_trade.visualization.trading_dashboard import trading_dashboard_figure

    res, bars, sig, strat = _other(viz_backtest, "liberal")
    t0 = next(t for t in res.trades if "tp1_offset" in t.info)
    lo, hi = max(0, t0.entry_bar - 20), min(len(bars), t0.exit_bar + 20)
    fig = trading_dashboard_figure(res, bars, sig, strat, start=lo, end=hi)
    (lvl,) = [t for t in fig.data if t.name == "TP1 level (first close past)"]
    tp1 = t0.entry_price + (1 if t0.side == "LONG" else -1) * t0.info["tp1_offset"]
    i = list(lvl.x).index(t0.entry_bar)
    assert lvl.y[i] == pytest.approx(tp1) and lvl.y[i + 1] == pytest.approx(tp1) and lvl.x[i + 1] == t0.exit_bar
    assert lvl.line.dash not in (T.TRAIN_DASH, T.REF_DASH)
    close = next(t for t in fig.data if t.name == "close")
    text = close.text[t0.entry_bar - lo]
    assert f"TP1 (first close past) {tp1:,.2f}" in text


def test_the_confidence_trace_names_its_formula_and_var_scale(viz_backtest):
    """NT-021 (5)."""
    res, bars, sig, strat = viz_backtest
    fig = _other_fig(viz_backtest, start=100, end=400)
    (conf,) = [t for t in fig.data if (t.name or "").startswith("confidence")]
    assert conf.name == "confidence: mean over h of exp(-var_h / var_scale)"
    assert f"var_scale {sig.var_scale:.4g}" in conf.hovertemplate


# ------------------------------------------------------------------ trade analytics
def test_sign_right_carries_a_wilson_interval_on_the_effective_count(viz_backtest):
    """NT-021 (6): the readout's [lo, hi] is visualization.stats.wilson on n_eff (the disjoint h1 windows)."""
    from neural_trade.visualization import stats as S
    from neural_trade.visualization.trade_analytics import trade_analytics_figure

    res, bars, sig, _ = viz_backtest
    fig = trade_analytics_figure(res, bars, signals=sig, horizon_steps=(10, 15, 20))
    text = fig.layout.annotations[8].text
    m = re.search(r"sign right (\d+)%(?: of \d+)? \[(\d+), (\d+)\] on n_eff (\d+)", text)
    assert m, text
    right, lo, hi, ne = (int(g) for g in m.groups())
    _, w_lo, w_hi = S.wilson(right / 100 * ne, ne)
    assert abs(lo - 100 * w_lo) <= 1 and abs(hi - 100 * w_hi) <= 1 and lo <= right <= hi
    assert ne < res.summary["n_trades"] or ne == res.summary["n_trades"]


def test_gross_uses_a_dash_no_reference_line_uses(viz_backtest):
    """NT-021 (7)."""
    from neural_trade.visualization.trade_analytics import trade_analytics_figure

    res, bars, sig, _ = viz_backtest
    fig = trade_analytics_figure(res, bars, signals=sig)
    gross = next(t for t in fig.data if t.name == "gross" and t.type == "scatter" and t.legend == "legend4")
    refs = {t.line.dash for t in fig.data if t.type == "scatter" and t.line is not None
            and t.line.color == T.NEUTRAL and t.line.dash}
    assert gross.line.dash not in refs | {T.REF_DASH, T.REF2_DASH, T.TRAIN_DASH, "solid", None}


def test_one_trade_draws_its_point_on_the_cumulative_panel(viz_backtest):
    """NT-021 (8): with n == 1 the lines have one point each, so they carry markers."""
    import dataclasses

    from neural_trade.visualization.trade_analytics import trade_analytics_figure

    res, bars, sig, _ = viz_backtest
    one = dataclasses.replace(res, trades=res.trades[:1])
    fig = trade_analytics_figure(one, bars, signals=sig)
    cum = [t for t in fig.data if t.legend == "legend4" and t.type == "scatter"]
    assert {t.name for t in cum} == {"gross", "net", "costs"} and all("markers" in t.mode for t in cum)
    many = trade_analytics_figure(res, bars, signals=sig)
    assert all(t.mode == "lines" for t in many.data if t.legend == "legend4" and t.type == "scatter")


# ------------------------------------------------------------------ NT-211: the block's name
def test_the_dashboard_names_the_block_it_shows(viz_backtest):
    """NT-211 (1, 3): 'test' by default, the caller's block otherwise (notebook 09 shows a dev block), in the
    whole-block tile, the window view's second tile and the x axis."""
    for kw, name in (({}, "test"), ({"block": "dev"}, "dev")):
        other = "dev" if name == "test" else "test"
        whole = _other_fig(viz_backtest, **kw)
        window = _other_fig(viz_backtest, start=100, end=400, **kw)
        for fig in (whole, window):
            text = fig.layout.title.text + fig.layout.xaxis.title.text
            assert f"whole {name} block" in text and f"bar of the {name} block" in text
            assert f"{other} block" not in text
