"""NT-058 (3): no module of the visualization package imports another module's private names.

A helper two modules share is public (no leading underscore) where it is defined, as ``indicator_evolution``'s are
since NT-058 (``discovered_indicators`` imported eight of its private helpers before). The check reads every module
of ``src/neural_trade/visualization`` with ``ast``: a ``from <module> import _name`` of a neural_trade module, and an
attribute ``alias._name`` of an imported neural_trade module, are private imports. The imports that remain are
listed in ``EXCEPTIONS`` with the reason each is still there; an entry that is no longer needed fails the test, so
the list only shrinks.
"""
from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "neural_trade" / "visualization"
PACKAGE_NAME = "neural_trade.visualization"

_OUTSIDE = ("defined outside the files of NT-058, which made the indicator views' shared helpers public; "
            "a later item makes it public where it is defined")

# (module of this package, the module it imports from, the private name): why the import is still there.
EXCEPTIONS = {
    ("analytics_confidence", "neural_trade.evaluation.report", "_frame_extra"):
        "the evaluation report's frame helper, " + _OUTSIDE,
    ("analytics_confidence", "neural_trade.evaluation.report", "_resolve_raw"):
        "the evaluation report's raw-delta helper, " + _OUTSIDE,
    ("analytics_direction", "neural_trade.evaluation.report", "_frame_extra"):
        "the evaluation report's frame helper, " + _OUTSIDE,
    ("analytics_direction", "neural_trade.evaluation.report", "_resolve_raw"):
        "the evaluation report's raw-delta helper, " + _OUTSIDE,
    ("analytics_confidence", "neural_trade.visualization.analytics_common", "_grid"):
        "the analytics figures' shared panel grid (analytics_common), " + _OUTSIDE,
    ("analytics_confidence", "neural_trade.visualization.analytics_common", "_labels"):
        "the analytics figures' shared horizon labels (analytics_common), " + _OUTSIDE,
    ("analytics_direction", "neural_trade.visualization.analytics_common", "_labels"):
        "the analytics figures' shared horizon labels (analytics_common), " + _OUTSIDE,
    ("analytics_delta", "neural_trade.visualization.analytics_common", "_rolling_corr"):
        "the analytics figures' shared rolling correlation (analytics_common), " + _OUTSIDE,
    ("analytics_delta", "neural_trade.visualization.analytics_common", "_rolling_mean"):
        "the analytics figures' shared rolling mean (analytics_common), " + _OUTSIDE,
    ("analytics_variance", "neural_trade.visualization.analytics_common", "_grid"):
        "the analytics figures' shared panel grid (analytics_common), " + _OUTSIDE,
    ("analytics_variance", "neural_trade.visualization.analytics_common", "_rolling_mean"):
        "the analytics figures' shared rolling mean (analytics_common), " + _OUTSIDE,
    ("comparison", "neural_trade.experiments.compare", "_dirs"):
        "the comparison engine's run-directory resolver (experiments/compare.py), " + _OUTSIDE,
    ("plotly_training", "neural_trade.visualization.qbox_dashboard", "_qbox_dashboard_html"):
        "the quantile-box dashboard's HTML builder (qbox_dashboard), " + _OUTSIDE,
}


def _private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _absolute(module: str, level: int) -> str:
    """A relative import's module as an absolute name, from this package."""
    if not level:
        return module
    parts = PACKAGE_NAME.split(".")
    base = ".".join(parts[:len(parts) - (level - 1)])
    return f"{base}.{module}" if module else base


def private_imports(source: str):
    """``[(module, private name, line)]`` that ``source`` (one module's code) takes from neural_trade modules."""
    tree = ast.parse(source)
    aliases, found = {}, []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = _absolute(node.module or "", node.level)
            for a in node.names:
                if module.startswith("neural_trade") and _private(a.name):
                    found.append((module, a.name, node.lineno))
                aliases[a.asname or a.name] = f"{module}.{a.name}"      # a module imported from its package
        elif isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases
                and _private(node.attr) and aliases[node.value.id].startswith("neural_trade")):
            found.append((aliases[node.value.id], node.attr, node.lineno))
    return found


def test_no_visualization_module_imports_another_modules_private_names():
    found = {}
    for path in sorted(PACKAGE.glob("*.py")):
        for module, name, line in private_imports(path.read_text(encoding="utf-8")):
            found.setdefault((path.stem, module, name), line)
    new = sorted(k for k in found if k not in EXCEPTIONS)
    assert not new, "\n".join(
        f"visualization/{m}.py:{found[(m, src, n)]} imports {n} from {src}, a private name of another module: make "
        f"it public where it is defined (NT-058), or list it in EXCEPTIONS with the reason" for m, src, n in new)
    stale = sorted(set(EXCEPTIONS) - set(found))
    assert not stale, "\n".join(f"visualization/{m}.py no longer imports {n} from {src}: remove its EXCEPTIONS entry"
                                for m, src, n in stale)


def test_every_exception_says_why():
    short = [k for k, why in EXCEPTIONS.items() if len(why) < 60]
    assert not short, f"say why each exception is still there: {short}"


def test_the_check_sees_each_kind_of_private_import():
    src = (
        "from neural_trade.visualization.indicator_evolution import _period_cols, label\n"
        "from .theme import _template\n"
        "from . import indicator_evolution as IE\n"
        "import neural_trade.visualization.theme as T\n"
        "from pandas import _libs\n"                                   # not neural_trade: not ours to judge
        "x = IE._summary, T._template, T.INK, IE.__doc__\n"
    )
    got = {(m, n) for m, n, _ in private_imports(src)}
    assert got == {("neural_trade.visualization.indicator_evolution", "_period_cols"),
                   ("neural_trade.visualization.theme", "_template"),
                   ("neural_trade.visualization.indicator_evolution", "_summary")}


def test_the_indicator_views_share_only_public_names():
    """The helpers discovered_indicators shares with indicator_evolution are public there (NT-058 (3))."""
    import neural_trade.visualization.discovered_indicators as DI
    import neural_trade.visualization.indicator_evolution as IE

    di = (PACKAGE / "discovered_indicators.py").read_text(encoding="utf-8")
    shared = [n for m, n, _ in private_imports(di)]
    assert shared == []
    tree = ast.parse(di)
    names = [a.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
             and node.module == "neural_trade.visualization.indicator_evolution" for a in node.names]
    assert len(names) >= 20 and all(hasattr(IE, n) and not _private(n) for n in names)
    assert DI.served_epoch is IE.served_epoch and DI.row_label is IE.row_label
