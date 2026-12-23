"""Helpers shared by the analytics figures (analytics_direction / _delta / _variance / _confidence)."""
from __future__ import annotations

import numpy as np

from neural_trade.metrics.statistics import roc_curve  # noqa: F401  (moved here in NT-027)
from neural_trade.visualization import theme as T

UP_COLOR = T.UP_COLOR       # realised class colours (violet / yellow): not a horizon colour
DOWN_COLOR = T.DOWN_COLOR


def _labels(frame, config):
    from neural_trade.metrics.direction_labels import direction_labels_np

    deadband = float(getattr(config, "DIR_DEADBAND_BPS", 0.0) or 0.0) if config is not None else 0.0
    return direction_labels_np(frame.y, frame.last_close, deadband)


def resolve_raw_heads(frame, raw_delta=None, delta_scale=None):
    """(raw price heads {h: [N]} or None, the betas {h: beta} or None): the one resolver of every analytics
    figure and table, the way ``evaluation.report.evaluate`` resolves them (NT-020).

    The raw heads: ``raw_delta`` ({h: array}, an [N, H] array, or a raw PredictionFrame), else what the frame
    carries (``frame.delta_raw`` / ``frame.meta["delta_raw"]``), else served / beta when every beta > 0, else
    None. The betas: ``delta_scale``, else ``frame.delta_scale`` / ``frame.meta["delta_scale"]``."""
    # report imports TensorFlow through the evaluation package: imported on use, as the figures always did
    from neural_trade.evaluation.report import _frame_extra, _resolve_raw

    betas = delta_scale if delta_scale is not None else _frame_extra(frame, "delta_scale")
    return _resolve_raw(frame, getattr(raw_delta, "delta", raw_delta), betas), betas


# ------------------------------------------------------------------ layout arithmetic (NT-020)
DESIGN_PX = 900          # the narrowest notebook output the figures are laid out for, in px
# Advance widths in em of the theme's sans (Segoe UI / system-ui), rounded up so that an estimate is never
# narrower than the browser draws it: the tests check titles, labels and table rows for overlap and clipping
# with these numbers instead of by eye.
_NARROW, _MID, _WIDE = set("iljI.,:;!|'`"), set("frt()[]{}/\\-·"), set("mwMW%@")


def _char_em(ch: str) -> float:
    if ch in _NARROW:
        return 0.30
    if ch in _MID or ch == " ":
        return 0.38
    if ch in _WIDE:
        return 0.92
    if ch.isdigit():
        return 0.58
    if ch.isupper():
        return 0.70
    if ch.isascii():
        return 0.56
    return 0.72                                  # arrows, Greek, ≈ ± ≤ and the like


def text_lines(text: str):
    """[(plain line, font px or None)] of a plotly text: split at <br>, tags dropped, the first inline
    ``font-size`` of each line kept (None: the element's own size)."""
    import html
    import re

    out, open_size = [], None                    # the size of a span still open from an earlier line
    for line in re.split(r"<br\s*/?>", text or ""):
        sizes = re.findall(r"font-size:\s*([\d.]+)px", line)
        out.append((html.unescape(re.sub(r"<[^>]+>", "", line)), float(sizes[0]) if sizes else open_size))
        tail = line.rsplit("</span>", 1)[-1] if "</span>" in line else line
        if "<span" in tail:
            found = re.findall(r"font-size:\s*([\d.]+)px", tail.rsplit("<span", 1)[-1])
            open_size = float(found[0]) if found else None
        elif "</span>" in line:
            open_size = None
    return out


def text_px(text: str, size: float) -> float:
    """Upper estimate of the drawn width in px of plotly ``text`` at font ``size`` (the widest line)."""
    return max((sum(_char_em(c) for c in line) * (sz or size) for line, sz in text_lines(text)), default=0.0)


def text_block_px(text: str, size: float, *, line: float = 1.3) -> float:
    """Height in px of plotly ``text`` (one line per <br>) at font ``size``."""
    return sum(line * (sz or size) for _, sz in text_lines(text))


def wrapped_lines(text: str, size: float, px: float) -> int:
    """Lines a table cell of width ``px`` (padding excluded) needs for ``text``: plotly wraps at spaces."""
    lines = 0
    for line, sz in text_lines(text):
        rows, cur = 1, ""
        for word in line.split(" "):
            trial = f"{cur} {word}" if cur else word
            if cur and text_px(trial, sz or size) > px:
                rows, cur = rows + 1, word
            else:
                cur = trial
        lines += rows
    return lines


def wrap_br(text: str, size: float, px: float) -> str:
    """``text`` (plain words, entities allowed, no tags) with a <br> at the last space before each line would
    be wider than ``px`` at font ``size``; existing <br> stay. A single word wider than ``px`` stays whole."""
    out = []
    for para in text.split("<br>"):
        cur = ""
        for word in para.split(" "):
            trial = f"{cur} {word}" if cur else word
            if cur and text_px(trial, size) > px:
                out.append(cur)
                cur = word
            else:
                cur = trial
        out.append(cur)
    return "<br>".join(out)


def table_rows_px(columns, widths, total_px: float, *, size: float, row_px: float, pad: float = 16.0):
    """Height in px of each row of a plotly table whose columns (lists of cell texts) share ``total_px`` in
    proportion to ``widths``: a cell that wraps to k lines makes its row ``row_px + (k - 1) * 2.1 * size``
    tall (measured on the scorecard in headless Edge: 22 px rows, 46 px with two lines at 11.5 px)."""
    col_px = [total_px * w / sum(widths) - pad for w in widths]
    n_rows = max(len(c) for c in columns)
    out = []
    for r in range(n_rows):
        k = max(wrapped_lines(str(c[r]), size, px) for c, px in zip(columns, col_px) if r < len(c))
        out.append(row_px + (k - 1) * 2.1 * size)
    return out


def inner_ticks(lo: float, hi: float, *, n: int = 5, margin=0.06):
    """Round tick values inside [lo, hi], none within ``margin`` of the span from either end (a label there
    would reach into the panel title above or the axis labels below), about ``n`` of them. ``margin``: one
    share for both ends, or (bottom, top)."""
    span = hi - lo
    if not (np.isfinite(span) and span > 0):
        return []
    raw = span / max(n, 1)
    mag = 10.0 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    m_lo, m_hi = (margin, margin) if np.isscalar(margin) else margin
    a, b = lo + m_lo * span, hi - m_hi * span
    vals = np.arange(np.ceil(a / step) * step, b + 1e-9 * span, step)
    return [float(round(v, 12)) + 0.0 for v in vals]


def contrast_ratio(a: str, b: str) -> float:
    """WCAG 2 contrast ratio of two colours ('#rrggbb' or 'rgb(a)(r, g, b[, alpha])'; alpha is ignored)."""
    def lum(c):
        c = c.strip()
        if c.startswith("#"):
            rgb = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
        else:
            rgb = [float(v) for v in c[c.index("(") + 1:c.index(")")].split(",")[:3]]
        lin = [v / 255 / 12.92 if v / 255 <= 0.04045 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _wilson(k, n, z=1.96):
    n = np.maximum(np.asarray(n, float), 1)
    p = np.asarray(k, float) / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, centre - half, centre + half


def _binned(x, y, n_bins=10):
    """Equal-count bins of x: (mean x, mean y, 95% CI of mean y, count)."""
    order = np.argsort(x)
    rows = []
    for idx in np.array_split(order, n_bins):
        if len(idx) < 2:
            continue
        yy = y[idx]
        half = 1.96 * yy.std(ddof=1) / np.sqrt(len(idx))
        rows.append((x[idx].mean(), yy.mean(), yy.mean() - half, yy.mean() + half, len(idx)))
    return np.array(rows)


def _rolling_mean(v, window, *, min_finite=None):
    """(end index, trailing mean) of every full window of ``v``.

    ``min_finite=None``: a plain mean, so one NaN in a window makes that window's mean NaN.
    ``min_finite=k``: the mean of the window's finite samples, NaN (a break in the line) where fewer
    than ``k`` of its ``window`` samples are finite. Without a missing value both give the same numbers."""
    v = np.asarray(v, float)
    if len(v) < window:
        return np.arange(len(v)), np.full(len(v), np.nan)
    k = np.ones(window) / window
    x = np.arange(window - 1, len(v))
    finite = np.isfinite(v)
    if min_finite is None or finite.all():
        return x, np.convolve(v, k, mode="valid")
    ones = np.ones(window)
    total = np.convolve(np.where(finite, v, 0.0), ones, mode="valid")
    count = np.rint(np.convolve(finite.astype(float), ones, mode="valid"))
    with np.errstate(invalid="ignore", divide="ignore"):
        return x, np.where(count >= max(int(min_finite), 1), total / np.maximum(count, 1), np.nan)


def _rolling_corr(a, b, window):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < window:
        return np.arange(0), np.array([])
    x, ma = _rolling_mean(a, window)
    _, mb = _rolling_mean(b, window)
    _, mab = _rolling_mean(a * b, window)
    _, maa = _rolling_mean(a * a, window)
    _, mbb = _rolling_mean(b * b, window)
    cov = mab - ma * mb
    den = np.sqrt(np.maximum(maa - ma ** 2, 0) * np.maximum(mbb - mb ** 2, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return x, np.where(den > 0, cov / den, np.nan)


def _grid(rows, titles, *, row_heights=None, vspace=0.09, specs=None, cols: int = 3):
    """``rows`` x ``cols`` panels, one column per horizon (``cols`` = the number of horizons, NT-042)."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles, vertical_spacing=vspace,
                        horizontal_spacing=0.06, row_heights=row_heights, specs=specs)
    fig.update_xaxes(title_standoff=6)      # keep x titles off the next row's subplot titles
    return fig


def _diag(fig, row, col, lo, hi, name="perfect"):
    import plotly.graph_objects as go

    # dashed, not dotted (dotted means training); one legend entry per reference name
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name=name, showlegend=col == 1,
                             legendgroup=f"ref-{name}", line=dict(color=T.NEUTRAL, dash="6px,3px", width=1.5),
                             hoverinfo="skip"),
                  row, col)
