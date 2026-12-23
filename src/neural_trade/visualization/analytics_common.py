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
