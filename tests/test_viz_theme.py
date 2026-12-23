"""NT-023: the theme's shared roles - one reference dash, a strategy palette, legend headings, empty panels.

No TensorFlow. The reference-dash test reads the source of every visualization module (an AST scan), so a
module that draws a reference line with a dash of its own fails here, not only in a rendered figure.
"""
from __future__ import annotations

import ast
import itertools
import re
from pathlib import Path

import numpy as np
import pytest

from neural_trade.visualization import theme as T
from tests._colour_vision import delta_e00, min_distance

VIZ = Path(T.__file__).parent
_PATTERN = re.compile(r"^\s*\d+(\.\d+)?(px|%)?(\s*,\s*\d+(\.\d+)?(px|%)?)+\s*$")
_NAMED = {"dash", "dot", "dashdot", "longdash", "longdashdot"}
_THEME_DASHES = {"REF_DASH", "REF2_DASH"}

# Modules that still draw reference lines with dashes of their own. Each is owned by an open branch or
# outside NT-023's files, and is listed in NT-023's report for its owner; the test fails on any NEW one,
# and on any module that leaves this list's file without being removed from it (so the list only shrinks).
PENDING = {
    "analytics_common.py": "the realised up-rate line '6px,3px' (NT-020's area)",
    "analytics_delta.py": "DIAG_DASH '6px,3px' for y = x (NT-020's branch)",
    "discovered_indicators.py": "BOUND_LINE '5px,4px' (open branch)",
    "indicator_evolution.py": "zero / textbook lines 'dash' (open branch)",
    "leaderboard_fig.py": "the zero line '6px,3px' (open branch)",
    "live_training.py": "every reference line 'dash' (its legend says 'dashed: the baseline')",
    "training_dashboard.py": "reference lines 'dash' (outside NT-023's files; NT-020's area)",
}
# Lines in NEUTRAL that are not reference lines: (module, constant) with the reason.
NOT_REFERENCE = {("analytics_variance.py", "_BAND_EDGE_DASH"): "the edges of a noise band, not a reference line"}


def _is_dash_literal(node) -> bool:
    return (isinstance(node, ast.Constant) and isinstance(node.value, str)
            and (node.value.strip() in _NAMED or bool(_PATTERN.match(node.value))))


def _is_neutral(node) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "NEUTRAL"


def _module_names(tree) -> dict:
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = node.value
    return out


def _resolve(node, names, depth=0):
    """A Name bound at module level is followed to its value (a theme attribute or a literal)."""
    if isinstance(node, ast.Name) and node.id in names and depth < 5:
        target, _ = _resolve(names[node.id], names, depth + 1)
        return target, node.id
    return node, None


def _violations(path: Path) -> list:
    """(line, what) of every reference line - a call or dict that sets the NEUTRAL colour - whose dash is
    a literal pattern (directly or through a module constant) instead of the theme's REF_DASH / REF2_DASH;
    and every module constant named *REF*_DASH that is a literal."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = _module_names(tree)
    out = []
    for name, value in names.items():
        if "REF" in name and name.endswith("_DASH") and _is_dash_literal(value):
            out.append((value.lineno, f"{name} = {value.value!r}"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            values = list(node.args) + [k.value for k in node.keywords]
            if not any(_is_neutral(v) for v in values):
                continue
            dashes = [k.value for k in node.keywords if k.arg in ("dash", "line_dash")]
            dashes += [a for a in node.args if _is_dash_literal(a) or isinstance(a, ast.Name)]
        elif isinstance(node, ast.FunctionDef):        # def f(..., color=T.NEUTRAL, dash=<literal>)
            args = node.args.args[-len(node.args.defaults):] if node.args.defaults else []
            kw = dict(zip([a.arg for a in args], node.args.defaults))
            kw.update({a.arg: d for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults) if d is not None})
            if not _is_neutral(kw.get("color")):
                continue
            dashes = [kw["dash"]] if "dash" in kw else []
        else:
            continue
        for d in dashes:
            target, via = _resolve(d, names)
            if via is not None and (path.name, via) in NOT_REFERENCE:
                continue
            if _is_dash_literal(target):
                out.append((getattr(d, "lineno", node.lineno), f"{via or 'literal'} = {target.value!r}"))
    return sorted(set(out))


def test_ref_dash_is_defined_once_in_the_theme():
    assert T.REF_DASH == "6px,3px" and T.REF2_DASH not in (T.REF_DASH, T.TRAIN_DASH, T.VAL_DASH)
    src = (VIZ / "theme.py").read_text(encoding="utf-8")
    assert len(re.findall(r"^REF_DASH\s*=", src, re.M)) == 1


def test_no_visualization_module_gives_a_reference_line_a_dash_of_its_own():
    """NT-023 (1): every reference line takes theme.REF_DASH (or REF2_DASH for a second one in a panel)."""
    found = {p.name: _violations(p) for p in sorted(VIZ.glob("*.py")) if p.name != "theme.py"}
    found = {k: v for k, v in found.items() if v}
    new = {k: v for k, v in found.items() if k not in PENDING}
    assert not new, f"reference lines with their own dash (use theme.REF_DASH): {new}"
    fixed = sorted(set(PENDING) - set(found))
    assert not fixed, f"these modules no longer define their own reference dash: drop them from PENDING: {fixed}"


def test_the_scan_catches_a_literal_reference_dash(tmp_path):
    """The scan is not vacuous: each way a module can set its own reference dash is caught."""
    p = tmp_path / "m.py"
    p.write_text("from neural_trade.visualization import theme as T\n"
                 "_REF_DASH = '5px,4px'\n"
                 "OTHER = '6px,3px'\n"
                 "def f(fig):\n"
                 "    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash='dash'))\n"
                 "    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash=OTHER))\n"
                 "    _h(fig, 'y', 0.0, T.NEUTRAL, '4px,3px')\n"
                 "    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash=T.REF_DASH))\n"
                 "def g(x, color=T.NEUTRAL, dash='8px,4px'):\n"
                 "    pass\n", encoding="utf-8")
    lines = [ln for ln, _ in _violations(p)]
    assert lines == [2, 5, 6, 7, 9], _violations(p)


@pytest.mark.parametrize("module, use", [
    ("analytics_confidence.py", "line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1)"),
    ("calibration_plots.py", "line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1)"),
    ("trade_analytics.py", "line=dict(color=T.NEUTRAL, width=1, dash=_REF_DASH)"),
    ("comparison.py", "line=dict(color=T.NEUTRAL, dash=_REF_DASH, width=1)"),
])
def test_a_literal_dash_put_into_a_scanned_module_fails_the_scan(tmp_path, module, use):
    """Mutation: the real module passes the scan; the same module with one reference line given a literal
    dash (the old pattern, so the value alone cannot tell) fails it at that line."""
    src = (VIZ / module).read_text(encoding="utf-8")
    assert module not in PENDING and use in src
    clean = tmp_path / module
    clean.write_text(src, encoding="utf-8")
    assert _violations(clean) == []
    mutated = tmp_path / ("mutated_" + module)
    mutated.write_text(src.replace(use, use.replace("dash=_REF_DASH", "dash='6px,3px'")
                                   .replace("dash=REF_DASH", "dash='6px,3px'"), 1), encoding="utf-8")
    line = src[:src.index(use)].count("\n") + 1
    assert [ln for ln, _ in _violations(mutated)] == [line]


# ------------------------------------------------------------------ colours
RESERVED = {
    **{f"h{i}": T.horizon_color(f"h{i}") for i in range(6)},
    "GOOD": T.GOOD, "WARNING": T.WARNING, "SERIOUS": T.SERIOUS, "CRITICAL": T.CRITICAL,
    "LONG/UP": T.LONG_COLOR, "SHORT/DOWN": T.SHORT_COLOR, "costs": T.COSTS_COLOR,
    "NEUTRAL": T.NEUTRAL, "INK": T.INK, "INK_2": T.INK_2, "MUTED": T.MUTED,
}
#: The pre-registered floor (CIEDE2000) between strategy colours, and from each to every reserved colour,
#: with normal vision and after a full deuteranopia simulation (Machado et al. 2009).
MIN_DE00 = 9.0


def _luminance(hex_):
    from tests._colour_vision import _linear

    return float(np.array([0.2126, 0.7152, 0.0722]) @ _linear(hex_))


def test_strategy_colours_are_distinct_from_every_reserved_role_also_for_a_deuteranope():
    """NT-023 (2): at least 4 strategy colours, none equal to a horizon, status, LONG / SHORT or costs colour,
    and at least MIN_DE00 apart from all of them and from each other, with normal vision and with
    deuteranopia; every one readable on the chart surface (contrast >= 3:1, WCAG for graphics)."""
    sc = list(T.STRATEGY_COLORS)
    assert len(sc) >= 4 and len(set(c.lower() for c in sc)) == len(sc)
    assert not {c.lower() for c in sc} & {c.lower() for c in RESERVED.values()}
    for cvd in (None, "deutan"):
        d, a, b = min_distance(sc, RESERVED.values(), cvd)
        assert d >= MIN_DE00, (cvd, a, b, round(d, 2))
    for c in sc:
        ratio = (_luminance(c) + 0.05) / (_luminance(T.SURFACE) + 0.05)
        assert ratio >= 3.0, (c, round(ratio, 2))


def test_the_colour_distance_is_ciede2000():
    """Sharma, Wu and Dalal (2005) test pairs 1, 7 and 17, and the simulation leaves greys grey."""
    from tests._colour_vision import _de00, lab

    assert _de00((50, 2.6772, -79.7751), (50, 0, -82.7485)) == pytest.approx(2.0425, abs=1e-4)
    assert _de00((50, 0, 0), (50, -1, 2)) == pytest.approx(2.3669, abs=1e-4)
    assert _de00((50, 2.5, 0), (73, 25, -18)) == pytest.approx(27.1492, abs=1e-4)
    assert np.allclose(lab("#808080", "deutan"), lab("#808080"), atol=0.5)
    assert delta_e00("#d95926", "#199e70", "deutan") < delta_e00("#d95926", "#199e70")   # red-green collapses


def test_no_other_series_slot_is_the_up_or_down_colour():
    """NT-023 (3): OTHER_SERIES (loss terms, learning rates, copies) never repeats UP / DOWN (LONG / SHORT),
    so a figure that shows both cannot confuse a series with a realised class or a side."""
    others = {c.lower() for c in T.OTHER_SERIES}
    assert T.UP_COLOR.lower() not in others and T.DOWN_COLOR.lower() not in others
    assert not others & {c.lower() for c in T.SERIES[:3]}            # nor a horizon colour
    assert len(T.OTHER_SERIES) == 7                                   # figures index the slots by position


# ------------------------------------------------------------------ legends and empty panels
def test_panel_legend_puts_its_title_on_top():
    """NT-023 (4): with the title on the left plotly.js ignored its width when wrapping, and cut the last keys."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, subplot_titles=("A panel", "B"))
    T.panel_legend(fig, "legend2", 1, 1, "A panel")
    leg = fig.layout.legend2
    assert leg.title.side == "top" and leg.orientation == "h"
    assert "A panel" not in [a.text for a in fig.layout.annotations]      # the subplot title made way


def test_empty_panels_counts_a_panel_whose_traces_hold_no_finite_value():
    """NT-023 (5): NaN / inf / None only (a metric never logged, legend-key placeholders) is an empty panel."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=3)
    fig.add_trace(go.Scatter(x=[1, 2, 3], y=[1.0, np.nan, 2.0]), 1, 1)          # partly finite: drawn
    fig.add_trace(go.Scatter(x=[1, 2], y=[np.nan, np.inf]), 1, 2)               # nothing finite
    fig.add_trace(go.Scatter(x=[None], y=[None], name="key"), 1, 2)             # a legend key only
    fig.add_trace(go.Bar(x=["a", "b"], y=[np.nan, np.nan]), 1, 3)               # categories, no values
    fig.add_trace(go.Bar(y=["a", "b"], x=[1.0, np.nan], orientation="h"), 2, 1)  # horizontal: x is the value
    fig.add_trace(go.Histogram(x=[np.nan, np.nan]), 2, 2)
    fig.add_trace(go.Heatmap(z=[[np.nan, 1.0]], y=["r"]), 2, 3)
    assert sorted(T.empty_panels(fig)) == ["y2", "y3", "y5"]
    # a saved figure (its JSON: NaN as null, or a plotly 6 typed array) reads the same
    import json

    saved = go.Figure(json.loads(fig.to_json()))
    assert sorted(T.empty_panels(saved)) == ["y2", "y3", "y5"]
    T.note_on_empty(fig)
    assert sum(a.text == "not logged in this run" for a in fig.layout.annotations) == 3
    assert T.empty_panels(fig) == []                     # a panel that says why it is empty is not empty


def test_a_panel_with_no_trace_is_empty_even_with_a_note_and_a_subplot_title_is_not_a_note():
    """The base rule stays: no trace at all is an empty panel. A subplot title (on the box's top edge) does not
    excuse a placeholder-only panel; a note inside the box, in paper or in the panel's own domain, does."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=3, subplot_titles=("a", "b", "c"))
    for c in (2, 3):
        fig.add_trace(go.Scatter(x=[None], y=[None]), 1, c)
    assert sorted(T.empty_panels(fig)) == ["y", "y2", "y3"]
    fig.add_annotation(x=0.5, y=0.5, xref="x3 domain", yref="y3 domain", text="not logged: why")
    assert sorted(T.empty_panels(fig)) == ["y", "y2"]
    sp = fig.get_subplot(1, 1)
    fig.add_annotation(x=sum(sp.xaxis.domain) / 2, y=0.5, xref="paper", yref="paper", text="not logged")
    assert sorted(T.empty_panels(fig)) == ["y", "y2"]      # no trace at all: empty whatever it carries


@pytest.mark.parametrize("pair", list(itertools.combinations(("h0", "h1", "h2"), 2)))
def test_horizon_colours_are_unchanged(pair):
    """D-014: h0 #3987e5, h1 #d95926, h2 #199e70 (the palette work leaves them alone)."""
    fixed = {"h0": "#3987e5", "h1": "#d95926", "h2": "#199e70"}
    assert all(T.horizon_color(h) == fixed[h] for h in pair)
