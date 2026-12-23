"""NT-020: the head-analytics figures at notebook widths (900-1100 px), checked by layout arithmetic.

Overlap, clipping and contrast are computed (``tests/_viz_layout.py``, ``analytics_common.text_px`` and
``contrast_ratio``), never judged by eye: the text-width estimate is an upper bound of what headless Edge draws.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from tests._viz_layout import (annotation_boxes, clipped, legend_boxes, overlaps, plot_area, tick_labels_too_wide,
                               title_box, title_too_wide, too_close, x_title_boxes, x_title_too_wide)

WIDTHS = (900, 1000, 1100)


def _figs(frame, config):
    from neural_trade.visualization.analytics_confidence import (coherence_analytics_figure,
                                                                 confidence_analytics_figure)
    from neural_trade.visualization.analytics_delta import delta_analytics_figure
    from neural_trade.visualization.analytics_direction import direction_analytics_figure

    return {"direction": direction_analytics_figure(frame, config),
            "delta": delta_analytics_figure(frame, config, raw_delta=frame.delta),
            "delta_no_raw": delta_analytics_figure(frame, config),
            "confidence": confidence_analytics_figure(frame, config, n_boot=50),
            "coherence": coherence_analytics_figure(frame, config, raw_delta=frame.delta)}


@pytest.fixture(scope="module")
def figs(viz_frame, viz_config):
    return _figs(viz_frame, viz_config)


# ------------------------------------------------------------------ the arithmetic itself
@pytest.mark.parametrize("text, size, drawn", [
    # widths headless Edge drew on the reference run's figures (before NT-020), in px
    ("h0 (10 bars): gap +0.004 [-0.030, +0.038] NOISE", 13, 273.0),
    ("Per-horizon errors on the dev block: n = 14,851 samples (10.3 days of 1-min bars)", 12, 431.0),
    ("h0: 8,659 scored · accuracy 52.1% vs always up 50.9%", 13, 304.0),
    ("Scorecard · labelled samples · definitions as in the evaluation report", 13, 389.0),
])
def test_text_width_estimate_is_a_tight_upper_bound(text, size, drawn):
    from neural_trade.visualization.analytics_common import text_px

    assert 1.0 <= text_px(text, size) / drawn <= 1.25


def test_text_lines_keep_the_size_of_a_span_over_its_lines():
    from neural_trade.visualization.analytics_common import text_lines

    lines = text_lines("<b>T</b><br><span style='font-size:12px;color:#fff'>a<br>b</span><br>c")
    assert [sz for _, sz in lines] == [None, 12.0, 12.0, None]


def test_contrast_ratio_matches_wcag():
    from neural_trade.visualization.analytics_common import contrast_ratio

    assert contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0)
    assert contrast_ratio("#777777", "rgb(255, 255, 255)") == pytest.approx(4.48, abs=0.01)


def test_wrapped_lines_and_inner_ticks():
    from neural_trade.visualization.analytics_common import inner_ticks, text_px, wrapped_lines

    w = text_px("aaaa aaaa", 10)
    assert wrapped_lines("aaaa aaaa", 10, w) == 1 and wrapped_lines("aaaa aaaa", 10, w - 1) == 2
    t = inner_ticks(-0.0575, 0.0575)
    assert t == [-0.05, -0.025, 0.0, 0.025, 0.05]
    t = inner_ticks(0, 36.7, margin=(0, 0.06))
    assert t[0] == 0 and t[-1] <= 36.7 * 0.94


# ------------------------------------------------------------------ every figure, every width
@pytest.mark.parametrize("name", ["direction", "delta", "delta_no_raw", "confidence", "coherence"])
@pytest.mark.parametrize("width", WIDTHS)
def test_no_title_or_note_overlaps_or_leaves_the_figure(figs, name, width):
    """Titles, notes and the legends drawn as panel headings (their titles and keys) never overlap."""
    fig = figs[name]
    boxes = annotation_boxes(fig, width) + legend_boxes(fig, width)
    assert not overlaps(boxes), overlaps(boxes)
    assert not clipped(boxes, width, fig.layout.height)
    assert not title_too_wide(fig, width)


@pytest.mark.parametrize("name", ["direction", "delta", "delta_no_raw", "confidence", "coherence"])
@pytest.mark.parametrize("width", (*WIDTHS, 1520))
def test_panel_headings_keep_clear_of_the_subtitle_and_the_x_titles(figs, name, width):
    """A panel heading is a legend with its title on its own line (NT-023): the row gaps hold both lines, so it
    never touches the figure's subtitle or the x titles of the row above."""
    fig = figs[name]
    bad = too_close(legend_boxes(fig, width), [title_box(fig, width)] + x_title_boxes(fig, width))
    assert not bad, bad


@pytest.mark.parametrize("width", WIDTHS)
def test_delta_scatter_notes_stay_inside_their_panel(figs, width):
    fig = figs["delta"]
    left, _, pw, _ = plot_area(fig, width)
    for box, a in zip(annotation_boxes(fig, width), [a for a in fig.layout.annotations if a.text]):
        if (a.xref or "").endswith(" domain"):
            dom = fig.layout["xaxis" + a.xref.split()[0][1:]].domain
            assert left + dom[0] * pw - 1 <= box.x0 and box.x1 <= left + dom[1] * pw + 1, a.text[:40]


# ------------------------------------------------------------------ direction
def test_direction_scorecard_has_room_for_every_row_at_900_px(figs, viz_frame):
    from neural_trade.visualization import analytics_direction as AD
    from neural_trade.visualization.analytics_common import wrapped_lines

    fig = figs["direction"]
    table = next(t for t in fig.data if t.type == "table")
    left, top, pw, ph = plot_area(fig, 900)
    room = (table.domain.y[1] - table.domain.y[0]) * ph
    widths = [w / sum(table.columnwidth) * pw - 16 for w in table.columnwidth]
    need = AD._HEADER_PX
    for r in range(len(table.cells.values[0])):
        k = max(wrapped_lines(str(col[r]), 11.5, w) for col, w in zip(table.cells.values, widths))
        need += AD._ROW_PX + (k - 1) * 2.1 * 11.5
    assert any(wrapped_lines(str(c), 11.5, w) > 1 for col, w in zip(table.cells.values[1:], widths[1:]) for c in col)
    assert room >= need


@pytest.mark.parametrize("split", ["test", "cal"])
def test_direction_y_ticks_keep_off_the_panel_corners(viz_frame, viz_config, split):
    from neural_trade.visualization.analytics_direction import direction_analytics_figure

    fr = copy.copy(viz_frame)
    fr.split = split
    fig = direction_analytics_figure(fr, viz_config)
    for row in (1, 2):
        for col in (1, 2, 3):
            ax = fig.get_subplot(row, col).yaxis
            lo, hi = ax.range
            assert ax.tickvals and max(ax.tickvals) <= hi - 0.06 * (hi - lo) + 1e-12
            if row == 2:
                assert min(ax.tickvals) >= lo + 0.06 * (hi - lo) - 1e-12


# ------------------------------------------------------------------ delta
def test_delta_ticks_and_gridlines_stay_out_of_the_shaded_margins(figs):
    fig = figs["delta"]
    for col in (1, 2, 3):
        sp = fig.get_subplot(2, col)
        xa, ya = sp.xaxis.plotly_name.replace("axis", ""), sp.yaxis.plotly_name.replace("axis", "")
        rects = [s for s in fig.layout.shapes if s.type == "rect" and s.xref == xa and s.yref == ya]
        assert len(rects) == 4
        (l_, r_, b_, t_) = rects
        assert sp.xaxis.tickvals and all(l_.x1 < v < r_.x0 for v in sp.xaxis.tickvals)
        assert sp.yaxis.tickvals and all(b_.y1 < v < t_.y0 for v in sp.yaxis.tickvals)


def test_delta_table_labels_stay_on_one_line_at_900_px(figs):
    from neural_trade.visualization.analytics_common import wrapped_lines

    fig = figs["delta"]
    table = next(t for t in fig.data if t.type == "table")
    _, _, pw, _ = plot_area(fig, 900)
    label_px = table.columnwidth[0] / sum(table.columnwidth) * pw - 16
    assert all(wrapped_lines(lab, 11, label_px) == 1 for lab in table.cells.values[0])


def test_delta_footer_without_raw_heads_is_hedged(figs):
    foot = next(a.text for a in figs["delta_no_raw"].layout.annotations if "Magnitude ordering" in (a.text or ""))
    assert "If these are the served deltas" in foot and "Served deltas: the ordering" not in foot
    foot = next(a.text for a in figs["delta"].layout.annotations if "Magnitude ordering" in (a.text or ""))
    assert "If these are" not in foot and "raw" in foot


# ------------------------------------------------------------------ confidence and coherence
def _under(color, bar, tick, edge):
    """What a 2 px tick line at ``tick`` must contrast with: its bar when on it or across its top (``edge``: 2 px
    in data units), else the panel."""
    from neural_trade.visualization import theme as T

    return [T.SURFACE] if tick > bar + edge else [color]


def test_reference_ticks_contrast_with_the_bars_under_them(figs):
    from neural_trade.visualization import theme as T
    from neural_trade.visualization.analytics_common import contrast_ratio

    fig = figs["coherence"]
    names = {(1, 2): "if the horizons voted independently", (2, 1): "if independent", (2, 2): "realised |y|"}
    checked = 0
    for (row, col), name in names.items():
        traces = list(fig.select_traces(row=row, col=col))
        bars = [t for t in traces if t.type == "bar"]
        tick = next(t for t in traces if t.name == name and t.x is not None and t.x[0] is not None)
        ya = fig.get_subplot(row, col).yaxis
        edge = 2.0 * ya.range[1] / ((ya.domain[1] - ya.domain[0]) * plot_area(fig, 1000)[3])
        for k, (x, y) in enumerate(zip(tick.x, tick.y)):
            under = []
            for b in bars:
                cols = b.marker.color if isinstance(b.marker.color, (list, tuple)) else [b.marker.color] * len(b.x)
                i = list(b.x).index(x)
                if b.y[i] is not None and np.isfinite(b.y[i]):
                    under += _under(cols[i], b.y[i], y, edge)
            ink = tick.marker.line.color[k]
            assert min(contrast_ratio(ink, u) for u in (under or [T.SURFACE])) >= 3.0, (name, x, ink, under)
            checked += 1
    assert checked >= 8 + 4 + 3
    # the legend keys of the ticks are light on the dark legend background
    keys = [t for t in fig.data if t.name in names.values() and t.x is not None and t.x[0] is None]
    assert len(keys) == 3 and all(t.marker.line.color == T.INK for t in keys)


def test_majority_line_is_labelled_as_this_blocks_hindsight_rate(figs):
    from neural_trade.visualization.analytics_confidence import MAJORITY_KEY

    names = {t.name for t in figs["confidence"].data if t.showlegend is not False}
    assert MAJORITY_KEY == "this block's majority (hindsight)" and MAJORITY_KEY in names
    assert not [n for n in names if n and "majority class" in n]


def test_subtitles_say_whether_p_up_is_calibrated(viz_frame, viz_config):
    from neural_trade.visualization.analytics_confidence import (coherence_analytics_figure,
                                                                 confidence_analytics_figure)

    raw = copy.copy(viz_frame)
    raw.direction_prob_calibrated = None
    for fn in (confidence_analytics_figure, coherence_analytics_figure):
        kw = {"n_boot": 0} if fn is confidence_analytics_figure else {}
        assert "· calibrated P(up)" in fn(viz_frame, viz_config, **kw).layout.title.text
        text = fn(raw, viz_config, **kw).layout.title.text
        assert "raw P(up) (no calibration applied)" in text and "· calibrated P(up)" not in text


@pytest.mark.parametrize("name", ["direction", "delta", "delta_no_raw", "confidence", "coherence"])
@pytest.mark.parametrize("width", WIDTHS)
def test_x_titles_and_category_ticks_fit_their_columns(figs, name, width):
    """Neighbouring columns' x titles never meet, and each decile tick label fits its slot (NT-020)."""
    fig = figs[name]
    assert x_title_too_wide(fig, width) == []
    assert tick_labels_too_wide(fig, width) == []
