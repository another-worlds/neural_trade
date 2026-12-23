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
_FRAGMENT = re.compile(r"px\s*,|,\s*\d+(\.\d+)?px")      # part of a pattern built in an f-string
_NUM = r"(\d+(\.\d+)?|%\w|\{\w*\})"                    # a number, or the place where one is formatted in
_PIECE = re.compile(rf"^\s*,?\s*{_NUM}px(\s*,\s*{_NUM}px)*\s*,?\s*$")     # '6px,' + '3px', '%dpx,%dpx', ['5px', '4px']
_NAMED = {"dash", "dot", "dashdot", "longdash", "longdashdot"}

# The scan looks from the dash side (NT-023, after QA of f78e832f): every dash literal in visualization/ outside
# theme.py is a violation, whatever colour, variable, dict, **kw or update_* call carries it, unless
# - its module is PENDING (it still draws reference lines with dashes of its own; the list only shrinks), or
# - (module, constant, literal) is on ALLOWED: a pattern that encodes a series, not a reference line, with its
#   reason. It is allowed in the one module-level constant that names it, nowhere else in the module.
PENDING = {
    "analytics_common.py": "the realised up-rate line '6px,3px' (nt-020 / nt-446 have the file open)",
    "analytics_delta.py": "DIAG_DASH '6px,3px' for y = x (nt-020 / nt-446 have the file open)",
    "discovered_indicators.py": "the textbook and bound lines (nt-403 has the file open)",
    "indicator_evolution.py": "zero / textbook lines and the MACD roles (nt-403 has the file open)",
    "leaderboard_fig.py": "the zero line '6px,3px' (nt-343 / nt-445 have the file open)",
    "live_training.py": "every reference line 'dash' (outside NT-023's files; no branch has it open: a backlog item)",
    "training_dashboard.py": "reference lines 'dash' (outside NT-023's files; only the lead's nt-batch trees touch it)",
}
ALLOWED = {
    ("analytics_variance.py", "_BAND_EDGE_DASH", "dash"): "the two edges of the noise band over the bars",
    ("calibration_plots.py", "RAW_DASH", "dash"): "the raw P(up) series in its horizon colour",
    ("trading_dashboard.py", "_LEVELS", "8px,2px,2px,2px"): "the TP1 level of a trade (a series of levels)",
    ("trading_dashboard.py", "_LEVELS", "14px,4px"): "the take-profit level of a trade",
    ("trading_dashboard.py", "_LEVELS", "6px,6px"): "the stop level of a trade",
}
#: Dotted means training (D-014), so only the modules that draw training curves may use the theme's training dash.
TRAINING_MODULES = {"live_training.py", "training_dashboard.py"}


def _literals(path: Path) -> list:
    """(line, literal, constant) of every dash literal in a module: a string that is a plotly dash name, a dash
    pattern or a piece one is built from. ``constant`` names the module-level constant that holds it, or ''."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    in_fstring = {id(v) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr) for v in n.values}
    holder = {id(c): st.targets[0].id for st in tree.body
              if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
              for c in ast.walk(st.value)}
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            v = n.value
            if (v.strip() in _NAMED or _PATTERN.match(v) or _PIECE.match(v)
                    or (id(n) in in_fstring and _FRAGMENT.search(v))):
                out.append((n.lineno, v, holder.get(id(n), "")))
    return sorted(set(out))


def _training_dash_uses(path: Path) -> list:
    """(line, name) of every use of the theme's training dash, as an attribute or an imported name."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    used = [n for n in ast.walk(tree) if (isinstance(n, ast.Attribute) and n.attr == "TRAIN_DASH")
            or (isinstance(n, ast.Name) and n.id == "TRAIN_DASH")
            or (isinstance(n, ast.alias) and n.name == "TRAIN_DASH")
            or (isinstance(n, ast.Constant) and n.value == "TRAIN_DASH")]
    return sorted({(getattr(n, "lineno", 0), "TRAIN_DASH") for n in used})


def _violations(path: Path) -> list:
    dotted = [] if path.name in TRAINING_MODULES else _training_dash_uses(path)
    if path.name in PENDING:
        return dotted
    own = [(ln, v) for ln, v, const in _literals(path) if (path.name, const, v.strip()) not in ALLOWED]
    return sorted(own + dotted)


def test_ref_dash_is_defined_once_in_the_theme():
    assert T.REF_DASH == "6px,3px" and T.REF2_DASH not in (T.REF_DASH, T.TRAIN_DASH, T.VAL_DASH)
    assert T.SERIES_DASH not in (T.REF_DASH, T.REF2_DASH) and T.SERIES2_DASH not in (T.REF_DASH, T.REF2_DASH)
    src = (VIZ / "theme.py").read_text(encoding="utf-8")
    assert len(re.findall(r"^REF_DASH\s*=", src, re.M)) == 1


def test_no_visualization_module_has_a_dash_literal_of_its_own():
    """NT-023 (1): every dash comes from the theme (REF_DASH, REF2_DASH, SERIES_DASH, TRAIN_DASH, ...)."""
    files = [p for p in sorted(VIZ.glob("*.py")) if p.name != "theme.py"]
    found = {p.name: _violations(p) for p in files}
    found = {k: v for k, v in found.items() if v}
    assert not found, f"dash literals outside the theme (use theme.REF_DASH or a theme series dash): {found}"
    clean = sorted(k for k in PENDING if not _literals(VIZ / k))
    assert not clean, f"these modules no longer have a dash literal: drop them from PENDING: {clean}"
    unused = sorted(k for k in ALLOWED if not any((c, v.strip()) == k[1:] for _, v, c in _literals(VIZ / k[0])))
    assert not unused, f"ALLOWED entries no module uses any more: {unused}"


# QA's attack shapes (qa023/scan_attack.py): each hides a literal dash from a colour-side scan.
_ATTACKS = {
    "dict_literal": "D = {'color': T.NEUTRAL, 'dash': '5px,4px'}\n",
    "fstring": "def f(fig):\n    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash=f'{5}px,4px'))\n",
    "neutral_via_local": "def f(fig):\n    c = T.NEUTRAL\n    fig.add_hline(y=0, line=dict(color=c, dash='dash'))\n",
    "dash_via_local": "def f(fig):\n    d = '5px,4px'\n    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash=d))\n",
    "neutral_module_const": "C = T.NEUTRAL\ndef f(fig):\n    fig.add_hline(y=0, line=dict(color=C, dash='dash'))\n",
    "kwargs_passed_on": "def f(fig, **kw):\n    fig.add_hline(y=0, line_color=T.NEUTRAL, **kw)\nf(None, line_dash='dash')\n",
    "line_dict_elsewhere": "L = dict(width=1, dash='5px,4px')\ndef f(fig):\n    fig.add_hline(y=0, line=L, line_color=T.NEUTRAL)\n",
    "update_shapes": "def f(fig):\n    fig.add_hline(y=0, line_color=T.NEUTRAL)\n    fig.update_shapes(line_dash='dash')\n",
    "named_neutral_import": "from neural_trade.visualization.theme import NEUTRAL\n"
                            "def f(fig):\n    fig.add_hline(y=0, line=dict(color=NEUTRAL, dash='dash'))\n",
    "line_dash_kw": "def f(fig):\n    fig.add_hline(y=0, line_color=T.NEUTRAL, line_dash='dash')\n",
    "grey_hex_ref": "def f(fig):\n    fig.add_hline(y=0, line=dict(color='#888888', dash='dot'))\n",
    "class_attr": "class K:\n    D = '5px,4px'\n    def f(self, fig):\n"
                  "        fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash=self.D))\n",
    "func_default_positional_color": "def g(fig, y, color=T.NEUTRAL, dash='dash'):\n    pass\n",
    "dash_from_dict_lookup": "DASHES = {'ref': '5px,4px'}\n"
                             "def f(fig):\n    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash=DASHES['ref']))\n",
    # the second round (qa023/scan_attack2.py): patterns put together at run time, and the training dash itself
    "concatenated": "def f(fig):\n    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash='6px,' + '3px'))\n",
    "percent_format": "def f(fig):\n    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash='%dpx,%dpx' % (5, 4)))\n",
    "str_format": "def f(fig):\n    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash='{}px,{}px'.format(5, 4)))\n",
    "joined": "def f(fig):\n    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash=','.join(['5px', '4px'])))\n",
    "training_dash": "def f(fig):\n    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash=T.TRAIN_DASH))\n",
    "training_dash_imported": "from neural_trade.visualization.theme import TRAIN_DASH as D\n"
                              "def f(fig):\n    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash=D))\n",
}


@pytest.mark.parametrize("name", sorted(_ATTACKS))
def test_the_scan_catches_every_way_of_hiding_a_literal_dash(tmp_path, name):
    body = "from neural_trade.visualization import theme as T\n" + _ATTACKS[name]
    p = tmp_path / "m.py"
    p.write_text(body, encoding="utf-8")
    found = _violations(p)
    lines = body.splitlines()
    assert found, name
    assert all(v in lines[ln - 1] for ln, v in found), (name, found)        # it fails at the literal
    clean = tmp_path / "ok.py"
    clean.write_text("from neural_trade.visualization import theme as T\n"
                     "def f(fig):\n    fig.add_hline(y=0, line=dict(color=T.NEUTRAL, dash=T.REF_DASH))\n",
                     encoding="utf-8")
    assert _violations(clean) == []


@pytest.mark.parametrize("module, line", [
    ("calibration_plots.py", "    fig.add_hline(y=0.5, line=dict(color=T.NEUTRAL, dash='dash'))"),
    ("analytics_variance.py", "    fig.add_hline(y=1.0, line=dict(color=T.NEUTRAL, dash='dash'))"),
    ("trading_dashboard.py", "    fig.add_hline(y=0.0, line=dict(color=T.NEUTRAL, dash='14px,4px'))"),
])
def test_an_allowed_pattern_is_allowed_only_in_its_own_constant(tmp_path, module, line):
    """A pattern on ALLOWED stands for one series: the same pattern on a new reference line fails the scan."""
    src = (VIZ / module).read_text(encoding="utf-8")
    p = tmp_path / module
    p.write_text(src, encoding="utf-8")
    assert _violations(p) == []
    p.write_text(src + f"\n\ndef _new(fig):\n{line}\n", encoding="utf-8")
    assert [ln for ln, _ in _violations(p)] == [len(src.splitlines()) + 4]


@pytest.mark.parametrize("module, use", [
    ("analytics_confidence.py", "line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1)"),
    ("calibration_plots.py", "line=dict(color=T.NEUTRAL, dash=REF_DASH, width=1)"),
    ("trade_analytics.py", "line=dict(color=T.NEUTRAL, width=1, dash=_REF_DASH)"),
    ("comparison.py", "line=dict(color=T.NEUTRAL, dash=_REF_DASH, width=1)"),
    ("eval_report.py", "line_dash=T.REF_DASH"),
])
def test_a_literal_dash_put_into_a_scanned_module_fails_the_scan(tmp_path, module, use):
    """Mutation: the real module passes the scan; the same module with one reference line given a literal
    dash (the theme's own pattern, so the value alone cannot tell) fails it at that line."""
    src = (VIZ / module).read_text(encoding="utf-8")
    assert module not in PENDING and use in src
    clean = tmp_path / module
    clean.write_text(src, encoding="utf-8")
    assert _violations(clean) == []
    (tmp_path / "mutated").mkdir()
    mutated = tmp_path / "mutated" / module                 # same name: its ALLOWED entries still apply
    lit = use.replace("_REF_DASH", "'6px,3px'").replace("T.REF_DASH", "'6px,3px'").replace("REF_DASH", "'6px,3px'")
    mutated.write_text(src.replace(use, lit, 1), encoding="utf-8")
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
    fig.add_annotation(x=0.5, y=1.08, xref="x2 domain", yref="y2 domain", text="a heading above panel 2")
    assert sorted(T.empty_panels(fig)) == ["y", "y2", "y3"]            # outside its panel: not a note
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
