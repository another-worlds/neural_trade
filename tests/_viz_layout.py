"""Layout arithmetic for the figure tests (NT-020): where plotly puts titles, table rows and labels, in px.

The widths come from ``analytics_common.text_px`` (an upper estimate, 1.1-1.15x the widths headless Edge
draws on the reference run), so a test that finds no overlap here finds none in the browser. Plotly's own
geometry is followed: paper and axis-domain references, the anchors, the margins of ``layout.margin``.
"""
from __future__ import annotations

from typing import List, NamedTuple

from neural_trade.visualization.analytics_common import text_lines, text_px

LINE = 1.3                    # plotly's line height, in font sizes


class Box(NamedTuple):
    text: str
    x0: float
    x1: float
    y0: float
    y1: float


def plot_area(fig, width: float):
    """(left, top, plot width, plot height) in px for a figure drawn ``width`` px wide."""
    m = fig.layout.margin
    left = 80 if m.l is None else m.l
    right = 80 if m.r is None else m.r
    top = 100 if m.t is None else m.t
    bottom = 80 if m.b is None else m.b
    return left, top, width - left - right, fig.layout.height - top - bottom


def _domain(fig, ref: str, axis: str):
    name = ref.replace(" domain", "")
    key = (axis + "axis" + name[1:]) if len(name) > 1 else axis + "axis"
    return fig.layout[key].domain


def annotation_boxes(fig, width: float, *, base: float = 12.0) -> List[Box]:
    """The drawn box of every annotation with text, at figure ``width``."""
    left, top, pw, ph = plot_area(fig, width)
    out = []
    for a in fig.layout.annotations or ():
        if not a.text:
            continue
        size = (a.font.size if a.font and a.font.size else base)
        w = text_px(a.text, size)
        h = sum(LINE * (sz or size) for _, sz in text_lines(a.text))
        xr, yr = a.xref or "paper", a.yref or "paper"
        x = a.x if a.x is not None else 0.5
        y = a.y if a.y is not None else 0.5
        if xr != "paper":
            d = _domain(fig, xr, "x")
            x = d[0] + x * (d[1] - d[0])
        if yr != "paper":
            d = _domain(fig, yr, "y")
            y = d[0] + y * (d[1] - d[0])
        xp, yp = left + x * pw, top + (1 - y) * ph - (a.yshift or 0)
        xa = a.xanchor if a.xanchor not in (None, "auto") else "center"
        ya = a.yanchor if a.yanchor not in (None, "auto") else "middle"
        x0 = {"left": xp, "center": xp - w / 2, "right": xp - w}[xa]
        y0 = {"top": yp, "middle": yp - h / 2, "bottom": yp - h}[ya]
        out.append(Box(a.text, x0, x0 + w, y0, y0 + h))
    return out


def title_box(fig, width: float, *, size: float = 15.0, first: float = 9.0) -> Box:
    """The drawn box of the figure title and its subtitle lines: from ``first`` px below the figure's top, the
    middle of the first line (headless Chrome, a 1:1 render of the direction figure, 2026-12-23)."""
    lines = text_lines(fig.layout.title.text or "")
    h = [LINE * (sz or size) for _, sz in lines]
    y0 = first - h[0] / 2
    return Box("[title]", 0.01 * width, 0.01 * width + max(text_px(t, sz or size) for t, sz in lines), y0, y0 + sum(h))


def x_title_boxes(fig, width: float, *, size: float = 12.0) -> List[Box]:
    """The drawn box of every x-axis title below its axis. plotly.js puts the first baseline 10 px and three
    font sizes under the axis line when its tick labels are drawn (two without), unless ``standoff`` is set."""
    left, top, pw, ph = plot_area(fig, width)
    out = []
    for _, ax in _x_axes(fig):
        text = ax.title.text if ax.title else None
        if not text or ax.side == "top" or (ax.title.standoff is not None):
            continue
        fs = ax.title.font.size if ax.title.font and ax.title.font.size else size
        ydom = _domain(fig, ax.anchor or "y", "y")
        base = top + (1 - ydom[0]) * ph + 10 + fs * (2 if ax.showticklabels is False else 3)
        lines = text_lines(text)
        w = max(text_px(t, sz or fs) for t, sz in lines)
        xm = left + (ax.domain[0] + ax.domain[1]) / 2 * pw
        out.append(Box("[x title] " + text, xm - w / 2, xm + w / 2, base - fs, base + 0.3 * fs
                       + LINE * fs * (len(lines) - 1)))
    return out


def too_close(heads: List[Box], others: List[Box], *, gap: float = 6.0):
    """Pairs (heading, other box) that share columns of the figure and are less than ``gap`` px apart in y."""
    bad = []
    for a in heads:
        for b in others:
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 0 and max(a.y0 - b.y1, b.y0 - a.y1) < gap:
                bad.append((a.text[:60], b.text[:60], round(max(a.y0 - b.y1, b.y0 - a.y1), 1)))
    return bad


def overlaps(boxes: List[Box], *, tol: float = 1.0):
    """Pairs of boxes that intersect by more than ``tol`` px in both directions."""
    bad = []
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if min(a.x1, b.x1) - max(a.x0, b.x0) > tol and min(a.y1, b.y1) - max(a.y0, b.y0) > tol:
                bad.append((a.text[:60], b.text[:60]))
    return bad


def clipped(boxes: List[Box], width: float, height: float):
    """Boxes that reach beyond the figure."""
    return [b.text[:60] for b in boxes if b.x0 < 0 or b.x1 > width or b.y0 < 0 or b.y1 > height]


def title_too_wide(fig, width: float) -> List[str]:
    """Lines of the figure title (and its subtitle) wider than the figure at ``width`` (title at x 0.01)."""
    size = 15.0
    return [line for line, sz in text_lines(fig.layout.title.text or "")
            if 0.01 * width + text_px(line, sz or size) > width]


def _x_axes(fig):
    """(layout key, axis) of every visible x axis."""
    return [(k, fig.layout[k]) for k in fig.layout if k.startswith("xaxis") and fig.layout[k].visible is not False]


def x_title_too_wide(fig, width: float, *, size: float = 12.0, gap: float = 8.0) -> List[str]:
    """X-axis title lines wider than their column pitch (the axis width plus the gap to the next column), so
    that the titles of neighbouring columns would meet. Titles are centred on their axis."""
    left, _, pw, _ = plot_area(fig, width)
    doms = sorted({tuple(ax.domain) for _, ax in _x_axes(fig)})
    bad = []
    for _, ax in _x_axes(fig):
        text = ax.title.text if ax.title else None
        if not text:
            continue
        d0, d1 = ax.domain
        nxt = [a for a, _ in doms if a >= d1 - 1e-9]
        prv = [b for _, b in doms if b <= d0 + 1e-9]
        room_r = ((min(nxt) - d1) * pw / 2 if nxt else (1 - d1) * pw + 20) + (d1 - d0) * pw / 2
        room_l = ((d0 - max(prv)) * pw / 2 if prv else d0 * pw + left) + (d1 - d0) * pw / 2
        half = min(room_r, room_l) - gap / 2
        bad += [line for line, sz in text_lines(text) if text_px(line, sz or size) / 2 > half]
    return bad


def tick_labels_too_wide(fig, width: float, *, size: float = 11.0, gap: float = 2.0) -> List[str]:
    """Lines of an array-mode tick label wider than the slot between its neighbours (category axes: the axis
    width over the number of categories)."""
    _, _, pw, _ = plot_area(fig, width)
    bad = []
    for _, ax in _x_axes(fig):
        if ax.tickmode != "array" or not ax.ticktext or ax.type != "category":
            continue
        slot = (ax.domain[1] - ax.domain[0]) * pw / len(ax.ticktext)
        fsize = ax.tickfont.size if ax.tickfont and ax.tickfont.size else size
        bad += [line for t in ax.ticktext for line, sz in text_lines(t) if text_px(line, sz or fsize) > slot - gap]
    return bad


KEY_W, KEY_ROW = 40.0, 20.0       # a legend key's swatch and spacing (itemwidth 30), and one row of keys


def legend_boxes(fig, width: float) -> List[Box]:
    """The drawn box of every legend with a title or a visible key, at figure ``width``: the title (on top,
    or to the left of the keys), then the keys, horizontal ones wrapped at the figure's right edge as plotly
    wraps them. Font sizes from the legend (11 px keys, 12 px titles unless set)."""
    left, top, pw, ph = plot_area(fig, width)
    out = []
    for k in fig.layout:
        if not k.startswith("legend") or fig.layout[k] is None:
            continue
        lg = fig.layout[k]
        keys, seen = [], set()
        for t in fig.data:
            if t.type == "table" or (t.legend or "legend") != k or t.showlegend is False or not t.name:
                continue
            g = t.legendgroup or t.name
            if g not in seen:
                seen.add(g)
                keys.append(t.name)
        title = lg.title.text if lg.title and lg.title.text else ""
        if not keys and not title or lg.visible is False or lg.x is None or lg.y is None:
            continue
        ksize = lg.font.size if lg.font and lg.font.size else 11.0
        tsize = lg.title.font.size if lg.title and lg.title.font and lg.title.font.size else 12.0
        tw = text_px(title, tsize) if title else 0.0
        th = sum(LINE * (sz or tsize) for _, sz in text_lines(title)) if title else 0.0
        side_left = bool(title) and (lg.title.side or "top").startswith("left")
        x0 = left + lg.x * pw if (lg.xref or "paper") == "paper" else lg.x
        kx0 = x0 + (tw + 6 if side_left else 0.0)
        widths = [text_px(n, ksize) + KEY_W for n in keys]
        if lg.orientation == "h":
            room, rows, used, kw = width - kx0, (1 if keys else 0), 0.0, 0.0
            for w in widths:
                if used and used + w > room:
                    rows, used = rows + 1, 0.0
                used += w
                kw = max(kw, used)
        else:
            rows, kw = len(keys), max(widths, default=0.0)
        kh = rows * KEY_ROW
        w = (tw + 6 + kw) if side_left else max(tw, kw)
        h = max(th, kh) if side_left else th + kh
        yp = top + (1 - lg.y) * ph
        ya = lg.yanchor if lg.yanchor not in (None, "auto") else "top"
        y0 = {"top": yp, "middle": yp - h / 2, "bottom": yp - h}[ya]
        out.append(Box(f"[{k}] " + (title or ", ".join(keys)), x0, x0 + w, y0, y0 + h))
    return out
