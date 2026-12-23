"""One visual system for every neural_trade figure: a dark Plotly template and fixed colour roles.

Colours come from a validated categorical palette (dark steps, checked for colour-blind
separation on the chart surface) and are assigned by role, never cycled:

* horizons: h0 / h1 / h2 always take slots 1-3 (blue, orange, aqua) in every figure; a run with
  more horizons (NT-042) gives h3, h4, h5 the fixed extension HORIZON_EXTENSION (cyan, magenta,
  olive), each checked against the reserved status, LONG / SHORT and costs colours
  (tests/test_horizons_n.py);
* train vs validation: the same colour, validation solid and training dotted;
* outcomes (win / loss, good / bad) use the status colours, always with a marker shape too.

    from neural_trade.visualization.theme import apply, HORIZON_COLORS
    fig = apply(go.Figure(...), title="...", height=500)
"""
from __future__ import annotations

import logging
from typing import Optional

from neural_trade.core.horizons import horizon_index

_log = logging.getLogger(__name__)

# ------------------------------------------------------------------ surfaces and ink
PAPER = "#121211"
SURFACE = "#1a1a19"
INK = "#f2f1ec"
INK_2 = "#c3c2b7"
MUTED = "#898781"
GRID = "#2c2c2a"
AXIS = "#383835"
NEUTRAL = "#9a9890"          # reference lines: "perfect", zero, 50%

# ------------------------------------------------------------------ categorical slots (dark steps)
SERIES = ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767")
HORIZONS = ("h0", "h1", "h2")          # the reference three (figures iterate over their frame's own keys)
#: h3, h4, h5 (NT-042, D-022): outside the reserved roles below by at least 30 CIE76 Delta E, and as
#: far from h0-h2 and from each other (the palette slots after h2 are SHORT, a pink the non-horizon
#: series use, a green that reads as GOOD, LONG, and a red next to CRITICAL, so none of them is free).
HORIZON_EXTENSION = ("#17becf", "#e7298a", "#bcbd22")


def horizon_color(h: str) -> str:
    """The fixed colour of horizon ``h``: SERIES[0..2] for h0-h2, then HORIZON_EXTENSION. Past h5 the
    extension repeats (logged): seven or more horizons have no distinct colour left."""
    i = horizon_index(h)
    if i < 3:
        return SERIES[i]
    j = i - 3
    if j >= len(HORIZON_EXTENSION):
        _log.warning("horizon %s has no colour of its own (%d horizon colours); it repeats %s", h,
                     3 + len(HORIZON_EXTENSION), HORIZON_EXTENSION[j % len(HORIZON_EXTENSION)])
    return HORIZON_EXTENSION[j % len(HORIZON_EXTENSION)]


class _HorizonColors(dict):
    """``{h0: blue, h1: orange, h2: aqua}`` that also answers h3 and up (``horizon_color``)."""

    def __missing__(self, key):
        try:
            return horizon_color(key)
        except ValueError:
            raise KeyError(key) from None

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


HORIZON_COLORS = _HorizonColors(zip(HORIZONS, SERIES[:3]))


def is_horizon_key(key) -> bool:
    """True for a horizon key: h0, h1, ..., h12 (NT-042: not only the reference three)."""
    try:
        horizon_index(key)
        return True
    except (ValueError, TypeError):
        return False


def horizons_of(obj=None) -> tuple:
    """The horizon keys a figure draws (NT-042): ``obj.horizons`` (PredictionFrame, SignalFrame, EvalReport,
    PredictionBatch), the ``h*`` keys of a mapping (``{h: ...}``, or a report dict's ``"horizons"``), the keys
    of ``obj.delta``, else the reference three."""
    from collections.abc import Mapping

    from neural_trade.core.horizons import keys_of

    hs = getattr(obj, "horizons", None)
    if hs and not isinstance(hs, Mapping):
        return tuple(hs)
    if isinstance(obj, Mapping):
        inner = obj.get("horizons")
        return keys_of(inner if isinstance(inner, Mapping) else obj, default=HORIZONS)
    delta = getattr(obj, "delta", None)
    if isinstance(delta, Mapping):
        return keys_of(delta, default=HORIZONS)
    return HORIZONS

# ------------------------------------------------------------------ status (never used for a series)
GOOD = "#0ca30c"
WARNING = "#fab219"
SERIOUS = "#ec835a"
CRITICAL = "#d03b3b"

# Up / long and down / short: violet and amber (never a horizon colour), always with a shape
# (triangle up / down). The realised class in the direction figures uses the same pair.
LONG_COLOR = UP_COLOR = SERIES[6]
SHORT_COLOR = DOWN_COLOR = SERIES[3]
# The cumulative costs line of the trade analytics (a pink no strategy, horizon or status colour uses).
COSTS_COLOR = SERIES[4]
# Strategies (NT-023 (2)): model strategies in the strategy comparison and anywhere several strategies are
# drawn together. Chosen by a search over hue x lightness x saturation for the largest smallest CIEDE2000
# distance, with normal vision and after a full deuteranopia simulation (Machado et al. 2009), to each other
# and to every reserved role: the six horizon colours, the four status colours, LONG / SHORT, COSTS and the
# grey inks (NEUTRAL, INK, INK_2, MUTED) the baselines use; each at least 3:1 against SURFACE. The smallest
# distance is 9.5 Delta E00 (normal and deutan), 5.1 with protanopia (tests/test_viz_theme.py).
STRATEGY_COLORS = ("#ffff99", "#b2ecff", "#3d818f", "#baf0a8")
# Categorical series that are not horizons (loss components, learning rates, indicator copies, runs): the
# slots after the three horizon colours, then neutral inks. Assign in this order, never cycle into h0-h2.
# SERIES[:3] are reserved for the horizons. Figures index these slots by position, so keep the order.
# Slot 2 was the palette green (#008300), which reads as the status colour GOOD; it is a tan now. Slots 0
# and 3 were SHORT / DOWN and LONG / UP themselves (NT-023 (3)): a learning-rate line read as "long", an
# indicator copy as "short"; they take two strategy colours now, which no side or class uses.
OTHER_SERIES = (STRATEGY_COLORS[2], COSTS_COLOR, "#a58d6a", STRATEGY_COLORS[1], SERIES[7], "#c3c2b7", "#8a8984")

VAL_DASH = "solid"
TRAIN_DASH = "dot"
ALT_DASH = "dashdot"         # a third reading of the same quantity (e.g. the Gaussian direction readout)
# Reference lines (NEUTRAL: zero, 50%, a target, y = x, break-even, a benchmark) use ONE explicit pattern
# (NT-023). An explicit pattern, not plotly's named "dash": at width 1 that is a 9 px dash, so a 30 px legend
# swatch shows one short bar that reads as solid. Never dotted: dotted means training (D-014).
# tests/test_viz_theme.py scans visualization/ for any other dash given to a reference line.
REF_DASH = "6px,3px"
# A second reference in the same panel (e.g. the calibration block's up-rate beside this block's): a
# dash-dot that still differs from solid at legend-swatch length.
REF2_DASH = "dashdot"
# A second (or third) series of the same quantity in one panel, never a reference line's pattern (NT-021 (7),
# NT-023): cumulative gross beside net, buy & hold beside the strategy, a repeated strategy colour.
SERIES_DASH = "12px,4px"
SERIES2_DASH = "8px,3px,2px,3px"

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
TEMPLATE_NAME = "neural_trade"


def _template():
    import plotly.graph_objects as go

    axis = dict(gridcolor=GRID, gridwidth=1, linecolor=AXIS, zerolinecolor=AXIS, zerolinewidth=1,
                tickfont=dict(color=MUTED, size=11), title=dict(font=dict(color=INK_2, size=12)),
                showspikes=True, spikecolor=MUTED, spikethickness=1, spikedash="dot", spikemode="across",
                spikesnap="cursor", automargin=True)
    return go.layout.Template(
        layout=go.Layout(
            font=dict(family=FONT, color=INK_2, size=12),
            title=dict(font=dict(color=INK, size=15), x=0.01, xanchor="left", yref="container", y=1.0,
                       yanchor="top", pad=dict(t=14)),
            paper_bgcolor=PAPER, plot_bgcolor=SURFACE, colorway=list(SERIES),
            xaxis=axis, yaxis=axis,
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=INK_2, size=11), itemsizing="constant", itemwidth=30,
                        groupclick="togglegroup"),
            hoverlabel=dict(bgcolor="#262624", bordercolor=AXIS, font=dict(color=INK, family=FONT, size=12)),
            margin=dict(l=64, r=24, t=72, b=48),
            annotationdefaults=dict(font=dict(color=INK_2, size=12)),
            shapedefaults=dict(line=dict(color=NEUTRAL)),
            bargap=0.15,
        ),
        data=dict(
            scatter=[go.Scatter(line=dict(width=2), marker=dict(size=7))],
            scattergl=[go.Scattergl(line=dict(width=1.5), marker=dict(size=5))],
            histogram=[go.Histogram(marker=dict(line=dict(width=0)))],
        ),
    )


def register() -> str:
    """Register the template with plotly (idempotent); returns its name."""
    import plotly.io as pio

    if TEMPLATE_NAME not in pio.templates:
        pio.templates[TEMPLATE_NAME] = _template()
    return TEMPLATE_NAME


def apply(fig, *, title: Optional[str] = None, height: Optional[int] = None, subtitle: Optional[str] = None,
          legend_top: bool = True):
    """Style ``fig`` with the template; ``subtitle`` goes on a second, smaller title line."""
    register()
    fig.update_layout(template=TEMPLATE_NAME)
    if title is not None:
        text = f"<b>{title}</b>" + (f"<br><span style='font-size:12px;color:{MUTED}'>{subtitle}</span>"
                                    if subtitle else "")
        fig.update_layout(title_text=text)
    if height is not None:
        fig.update_layout(height=height)
    if legend_top:
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0.0))
    # subplot titles are annotations: give them the secondary ink, a size below the figure title
    for a in fig.layout.annotations or ():
        if a.font is None or a.font.size in (None, 16):          # make_subplots sets 16
            a.update(font=dict(color=INK_2, size=12))
    return fig


def horizon_label(h: str, config=None) -> str:
    """'h1 (15 bars)' when the config knows the horizon steps, else 'h1'."""
    steps = getattr(config, "HORIZON_STEPS", None) if config is not None else None
    if steps is not None:
        i = horizon_index(h)
        if i < len(steps):
            return f"{h} ({steps[i]} bars)"
    return h


def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


_VALUE_ATTRS = ("y", "x", "z", "close", "open", "high", "low", "q1", "median", "lowerfence", "upperfence")


def _has_values(arr) -> Optional[bool]:
    """True when ``arr`` holds a drawable value (a finite number, or a non-empty category / date), False when
    it holds none (no entries, or only None / NaN / inf), None when there is no such array."""
    import numpy as np

    if arr is None:
        return None
    if isinstance(arr, dict):                 # plotly 6 typed array {'dtype', 'bdata'} (a saved figure's JSON)
        if "bdata" not in arr or "dtype" not in arr:
            return True
        import base64

        a = np.frombuffer(base64.b64decode(arr["bdata"]), dtype=np.dtype(arr["dtype"]))
        return bool(a.size) and bool(np.isfinite(a.astype(float)).any())
    a = np.asarray(arr, dtype=object).ravel()
    if not a.size:
        return False
    for v in a:
        if v is None:
            continue
        if isinstance(v, (bool, np.bool_)):
            return True
        if isinstance(v, (int, float, np.integer, np.floating)):
            if np.isfinite(v):
                return True
            continue
        if isinstance(v, str):
            if v.strip() and v.strip().lower() not in ("nan", "inf", "-inf"):
                return True
            continue
        return True                           # a date or another object plotly draws
    return False


def trace_has_data(t) -> bool:
    """True when trace ``t`` draws at least one point: its value axis (y, or x for a horizontal trace;
    z for a heatmap; close for a candlestick ...) holds a finite number. A trace whose values are all
    None, NaN or inf (a legend-key placeholder, or a metric that was never logged) draws nothing. A trace
    with no value array at all but a positional one (``x0``/``dx`` with ``y``) is judged by ``y``."""
    if getattr(t, "type", None) in ("heatmap", "contour", "histogram2d", "histogram2dcontour"):
        value = "z"
    else:
        value = "x" if getattr(t, "orientation", None) == "h" else "y"
    order = (value,) + tuple(a for a in _VALUE_ATTRS if a != value)
    seen = False
    for attr in order:
        try:
            arr = getattr(t, attr)
        except AttributeError:
            continue
        has = _has_values(arr)
        if has is None:
            continue
        seen = True
        if attr == value or attr in ("z", "close", "q1", "median"):
            return has            # the value axis decides; the category axis alone draws nothing
        if has:
            return True
    return not seen               # a trace kind with none of these arrays (e.g. an image): count it as drawn


def _annotated(fig, ref: str) -> bool:
    """True when an annotation sits inside panel ``ref`` (a "not logged" note): in the panel's own data
    coordinates, or in its domain or in paper coordinates strictly inside the panel's box. A subplot title sits on
    the box's top edge, so it does not count."""
    ax = fig.layout["yaxis" + ref[1:]]
    xa = fig.layout["xaxis" + ((ax.anchor or "x")[1:])]
    xd, yd = xa.domain or (0, 1), ax.domain or (0, 1)
    for a in fig.layout.annotations or ():
        yr, xr = a.yref or "y", a.xref or "x"
        if yr == ref:                                     # placed in the panel's own data coordinates
            return True
        if yr == ref + " domain" and a.y is not None and 0 < a.y < 1:   # inside the panel, not a heading above it
            if not xr.endswith(" domain") or a.x is None or 0 <= a.x <= 1:
                return True
        if yr == "paper" and (a.xref or "x") == "paper" and a.x is not None and a.y is not None:
            if xd[0] <= a.x <= xd[1] and yd[0] < a.y < yd[1]:
                return True
    return False


def empty_panels(fig) -> list:
    """Subplot axes that draw nothing. A panel is empty when it holds no trace (the base rule), or when its
    traces hold no finite value (a metric never logged, legend-key placeholders alone) AND it carries no
    annotation inside it (NT-023 (5)): a panel that shows a "not logged" note says why it is empty, so it is
    not counted. Used by the tests, by ``scripts/notebooks/check.py`` and by the dashboards to put a 'not
    logged' note instead of a blank frame."""
    domain = {"table", "pie", "indicator", "sunburst", "treemap", "sankey", "parcoords"}
    used_y, drawn_y = set(), set()
    for t in fig.data:
        if t.type in domain:
            continue
        y = getattr(t, "yaxis", None) or "y"
        used_y.add(y)
        if trace_has_data(t):
            drawn_y.add(y)
    out = []
    for name in fig.layout:
        if name.startswith("yaxis"):
            ref = "y" + name[5:]
            if ref not in used_y or (ref not in drawn_y and not _annotated(fig, ref)):
                out.append(ref)
    return out


def note_on_empty(fig, text: str = "not logged in this run"):
    """Write ``text`` in the middle of every empty panel, so a missing metric is visible as such."""
    for yref in empty_panels(fig):
        ax = fig.layout["yaxis" + yref[1:]]
        xref = ax.anchor or "x"
        xd = fig.layout["xaxis" + xref[1:]].domain or (0, 1)
        yd = ax.domain or (0, 1)
        fig.add_annotation(x=(xd[0] + xd[1]) / 2, y=(yd[0] + yd[1]) / 2, xref="paper", yref="paper",
                           text=text, showarrow=False, xanchor="center", yanchor="middle", font=dict(color=MUTED, size=12))
    return fig


def panel_legend(fig, legend_id: str, row: int, col: int, title: str):
    """Give one subplot its own legend, drawn as the panel's heading: the title on its own line, the keys
    in rows under it.

    The title sits on top (``side='top'``, NT-023 (4)): with ``side='left'`` plotly.js leaves the title's
    width out when it wraps the keys, so at 1000-1100 px the last keys ran past the panel and were cut.
    The panel's subplot title (if it has the same text) is removed so the two do not overlap.
    Traces join it with ``legend=legend_id``.
    """
    sp = fig.get_subplot(row, col)
    xd, yd = sp.xaxis.domain, sp.yaxis.domain
    fig.update_layout({legend_id: dict(
        title=dict(text=f"<b>{title}</b>", side="top", font=dict(color=INK_2, size=12)),
        orientation="h", x=xd[0], xanchor="left", y=yd[1] + 0.002, yanchor="bottom",
        font=dict(size=10, color=INK_2), bgcolor="rgba(0,0,0,0)", itemsizing="constant", itemwidth=30,
        groupclick="togglegroup", tracegroupgap=0)})
    keep = [a for a in (fig.layout.annotations or ()) if a.text != title]
    fig.layout.annotations = keep
    return fig


def positive(y):
    """Values for a log axis: non-positive entries become gaps instead of vertical drops to -inf."""
    import numpy as np

    if y is None:
        return None
    y = np.asarray(y, dtype=float).copy()
    y[~(y > 0)] = np.nan
    return y


def legend_once():
    """Closure: True the first time a legend group name is seen (show each group's legend entry once
    in a multi-panel figure where the same series appears in several panels)."""
    seen = set()

    def first(name: str) -> bool:
        if name in seen:
            return False
        seen.add(name)
        return True

    return first
