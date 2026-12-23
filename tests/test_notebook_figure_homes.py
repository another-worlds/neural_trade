"""Each figure has one home notebook (D-028, NT-045).

The test reads the cells that scripts/notebooks/build.py generates (not the saved notebooks, so it needs no
execution) and finds every figure and table a notebook draws, by any route the generator uses: a
``Visualizations.build`` key, a figure function, a helper or a session / explorer / panel method that draws one,
or a widget whose callback draws one. Every call in a code cell must be classified, either as a route in
``ROUTES`` or as drawing nothing in ``NOT_A_VIEW``: an unclassified call fails, so a new route cannot slip past.

A view drawn in two notebooks fails unless the second notebook is listed in ``EXCEPTIONS`` with its reason.
``BASE_VIEWS`` and ``BASE_WHERE`` are the inventory taken from build.py at the base commit (88bf4ddc): no view may
disappear, no view may lose a keyword argument it was drawn with (``applied=``, ``raw_delta=``, ``report=`` ...),
which is how a figure keeps its metrics, horizons and bands when it moves, and a notebook that stopped drawing a
view links to the notebook that draws it now.
"""
from __future__ import annotations

import ast
import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BUILD = REPO / "scripts" / "notebooks" / "build.py"


# --------------------------------------------------------------------------- routes
# The figure routes: call name -> the views it draws. A view's name is its Visualizations key where it has one.
# ``panel.*`` is ControlPanel in 06 and LivePanel in 10; their method names do not overlap.
FIGURE_ROUTES = {
    "split_overview_figure": ("split_overview",),
    # notebook 01's TrainingSession
    "session.widget": ("training_dashboard", "training_batch_loss"),   # its live curves and batch strip
    "session.curves_figure": ("training_dashboard",),
    "session.direction_figure": ("training_direction_detail",),
    "session.loss_terms_figure": ("training_loss_terms",),
    "session.batch_figure": ("training_batch_loss",),
    "session.health_html": ("training_health",),
    "training_health_html": ("training_health",),
    # BacktestExplorer: its widget's Run button draws the dashboard and the trade analytics
    "explorer.widget": ("trading_dashboard", "trade_analytics"),
    "explorer.dashboard": ("trading_dashboard",),
    "explorer.trade_analytics": ("trade_analytics",),
    "explorer.compare_strategies": ("strategy_comparison",),
    # CalibrationExplorer: its widget's Refit button draws the same two figures as .figures()
    "calib.widget": ("reliability", "interval_coverage"),
    "calib.figures": ("reliability", "interval_coverage"),
    "indicator_applied_periods": ("indicator_applied_periods",),
    "runs_comparison_figure": ("runs_comparison",),
    "ablation_deltas_figure": ("ablation_deltas",),
    # 06's ControlPanel
    "panel.board": ("leaderboard",),
    "panel.comparison": ("config_comparison",),
    # 08's long-run helpers: the progress figure, then notebook 01's dashboard and loss terms of the cell
    "show_progress": ("long_run_progress", "training_dashboard", "training_loss_terms"),
    # 10's LivePanel: its widget holds one tab per view
    "panel.widget": ("live_status", "live_alarm_strip", "live_alarms", "live_losses", "live_gradients",
                     "live_saturation", "live_distributions", "live_baselines"),
    "panel.status_html": ("live_status",),
    "panel.alarm_strip_html": ("live_alarm_strip",),
    "panel.alarms_figure": ("live_alarms",),
    "panel.losses_figure": ("live_losses",),
    "panel.gradients_figure": ("live_gradients",),
    "panel.saturation_figure": ("live_saturation",),
    "panel.distributions_figure": ("live_distributions",),
    "panel.baselines_figure": ("live_baselines",),
}

# The table routes (D-014 keeps every table too, so they are held to the same rule).
TABLE_ROUTES = {
    "split_table": ("split_table",),
    "report.to_markdown": ("eval_report_markdown",),
    "AT.baseline_table": ("baseline_table",),
    "AT.classification_table": ("classification_table",),
    "AT.delta_quality_table": ("delta_quality_table",),
    "AT.magnitude_ordering_table": ("magnitude_ordering_table",),
    "AT.alignment_table": ("alignment_table",),
    "AT.trailing_move_table": ("trailing_move_table",),
    "AT.run_settings_table": ("run_settings_table",),
    "indicator_summary": ("indicator_summary",),
    "discovered_table": ("discovered_table",),
    "explorer.summary_frame": ("backtest_summary",),
    "explorer.comparison_table": ("strategy_comparison_table",),
    "explorer.signal_summary": ("signal_summary",),
    "res.trades_frame": ("trades",),
    "calib.comparison_table": ("calibration_comparison_table",),
    "compare_runs": ("runs_table",),
    "show_results": ("long_run_results",),
    "run_report.overview_markdown": ("candidate_overview",),
    "run_report.blocks_table": ("candidate_blocks",),
    "run_report.key_numbers_table": ("candidate_key_numbers",),
    "run_report.candidate_cells_table": ("candidate_cells",),
    "panel.summary_text": ("control_panel_summary",),
    "panel.launcher": ("control_panel_launcher",),
}

ROUTES = {**FIGURE_ROUTES, **TABLE_ROUTES}

# Calls that draw nothing themselves: computation, loading, controls, and the wrappers that show a view
# another route already counted (``display``, ``AT.styled``, ``.show()``).
NOT_A_VIEW = frozenset({
    "AT.styled", "BacktestExplorer", "BacktestExplorer.from_run", "BaselineSet.fit", "BaselineSet.fit().fit_references",
    "CalibrationExplorer", "Config.from_yaml", "Config.from_yaml().override", "ControlPanel", "EvalReport.from_json",
    "HTML", "LivePanel.attach", "LivePanel.launch", "Markdown", "Path", "PredictionFrame.from_result",
    "Predictor.from_artifacts", "RunContext.create", "TrainingSession", "applied_periods", "attach_reference_context",
    "base_set.fit_references", "blocks[].bundle.meta.get", "blocks[][].to_numpy", "calib.click_refit", "ctx.path",
    "detail_window", "display", "evaluate", "exists", "explorer.click_run", "explorer.run",
    "explorer.signal_summary().items", "indicator_importance", "int", "isinstance", "json.loads", "launch", "len",
    "load_run_blocks", "np.percentile", "oos_frame.meta.get", "panel.session.wait", "panel.start_polling",
    "panel.unwatch", "panel.update", "panel.view.state", "panel.watch", "pd.DataFrame", "pd.Series", "pick_run",
    "metrics.is_file", "predictor.bundle.meta.get", "predictor.config.copy", "print", "progress", "read_text",
    "report.to_json", "results",
    "run_report.load_checked_block", "run_report.load_config", "run_report.load_saved_blocks", "session.start",
    "session.wait", "split_arrays", "tf.config.list_physical_devices", "trades.groupby", "trades.groupby()[].agg",
    "trades.tail", "tuple", "var_scale_from", "verify_run_dataset",
})
# Calls on a value that is already a view or a frame (a figure's .show(), a frame's .round()) count nothing new.
NEUTRAL_SUFFIXES = (".show", ".round")

# --------------------------------------------------------------------------- homes and exceptions
HOMES = {
    "split_overview": "00", "split_table": "00",
    # 01 trains the run: its training record and its evaluation report
    "training_dashboard": "01", "training_direction_detail": "01", "training_loss_terms": "01",
    "training_batch_loss": "01", "training_health": "01",
    "eval_report_markdown": "01", "baseline_table": "01", "classification_table": "01", "delta_quality_table": "01",
    # 02 backtests the whole block; 03 looks at a window and the trades
    "trading_dashboard": "02", "trade_analytics": "02", "strategy_comparison": "02", "backtest_summary": "02",
    "strategy_comparison_table": "02", "signal_summary": "03", "trades": "03",
    # 04: the heads of a saved run and their calibration
    "direction_analytics": "04", "delta_analytics": "04", "variance_analytics": "04", "confidence_analytics": "04",
    "coherence_analytics": "04", "magnitude_ordering_table": "04", "alignment_table": "04",
    "trailing_move_table": "04", "run_settings_table": "04", "reliability": "04", "interval_coverage": "04",
    "calibration_comparison_table": "04",
    "runs_comparison": "05", "ablation_deltas": "05", "runs_table": "05",
    "leaderboard": "06", "config_comparison": "06", "control_panel_summary": "06", "control_panel_launcher": "06",
    # 07: every indicator view
    "discovered_indicators": "07", "discovered_table": "07", "indicator_evolution": "07",
    "indicator_family_periods": "07", "indicator_applied_periods": "07", "indicator_summary": "07",
    "permutation_importance": "07",
    "long_run_progress": "08", "long_run_results": "08",
    "candidate_overview": "09", "candidate_blocks": "09", "candidate_key_numbers": "09", "candidate_cells": "09",
    "live_status": "10", "live_alarm_strip": "10", "live_alarms": "10", "live_losses": "10", "live_gradients": "10",
    "live_saturation": "10", "live_distributions": "10", "live_baselines": "10",
}

_CANDIDATE = ("09 shows one fixed saved run (candidate C1, a scenario cell of the 360-day model) from its own saved "
              "files only, with no training CSV and no fresh inference pass (NT-367); the home notebooks need the "
              "run's data file and its serving bundle (01 trains a new run; 02, 04 and 07 rebuild the blocks from "
              "the CSV), so they cannot show this run")
_NAMED_RUN = ("04 draws the training record only for a run the reader names in RUN_DIR (a CLI run or an engine cell "
              "that 01 did not train); with the default, the newest run, which 01 trained and draws, the cell prints "
              "one line linking to 01 and draws nothing (tested below)")
EXCEPTIONS = {
    ("03", "trading_dashboard"): "03 draws the dashboard on a window of BARS bars, the only view with stops, holding "
                                 "periods and entry-to-exit lines (drawn on 800 bars or fewer); 02 draws the whole "
                                 "block through its widget",
    ("04", "eval_report_markdown"): "04 re-scores any saved run with the baselines refit on its train block, so the "
                                    "noise tests appear for runs 01 did not train or trained before they existed; "
                                    "its heads section reads this report",
    ("04", "baseline_table"): "the re-scored report's table (see eval_report_markdown in 04)",
    ("04", "classification_table"): "the re-scored test block's numbers per horizon, beside the head analytics",
    ("04", "delta_quality_table"): "the re-scored test block's price-head errors, beside the head analytics",
    **{("04", view): _NAMED_RUN for view in (
        "training_health", "training_dashboard", "training_direction_detail", "training_loss_terms")},
    ("08", "training_dashboard"): "08 tracks the 360-day run in its detached process while it trains; 01 draws "
                                  "only the run 01 trains",
    ("08", "training_loss_terms"): "08 tracks the 360-day run in its detached process while it trains; 01 draws "
                                   "only the run 01 trains",
    **{("09", view): _CANDIDATE for view in (
        "training_health", "training_dashboard", "training_loss_terms", "indicator_evolution", "indicator_summary",
        "eval_report_markdown", "baseline_table", "classification_table", "delta_quality_table",
        "direction_analytics", "delta_analytics", "variance_analytics", "backtest_summary", "trading_dashboard",
        "trade_analytics")},
}

# The inventory of build.py at the base commit 88bf4ddc: every view and the keyword arguments it was drawn with
# (over every notebook). Taken with views_by_notebook() below on that commit's build.py.
BASE_VIEWS = {
    "ablation_deltas": (), "alignment_table": ("raw_delta",), "backtest_summary": ("styled",),
    "baseline_table": (), "calibration_comparison_table": ("styled",), "candidate_blocks": (),
    "candidate_cells": (), "candidate_key_numbers": (), "candidate_overview": ("candidate_id", "manifest_path"),
    "classification_table": (), "coherence_analytics": ("raw_delta",),
    "confidence_analytics": ("report", "var_scale"), "config_comparison": (), "control_panel_launcher": (),
    "control_panel_summary": (), "delta_analytics": ("raw_delta",),
    "delta_quality_table": ("delta_scale", "raw_delta"), "direction_analytics": ("max_points", "raw_delta"),
    "discovered_indicators": ("applied", "metrics", "ohlcv", "times", "window"),
    "discovered_table": ("metrics", "window"), "eval_report_markdown": (), "indicator_applied_periods": ("metrics",),
    "indicator_evolution": ("applied",), "indicator_family_periods": ("applied",), "indicator_summary": ("applied",),
    "interval_coverage": (), "leaderboard": (), "live_alarm_strip": (), "live_alarms": (), "live_baselines": (),
    "live_distributions": (), "live_gradients": (), "live_losses": (), "live_saturation": (), "live_status": (),
    "long_run_progress": (), "long_run_results": (), "magnitude_ordering_table": ("raw_delta",),
    "permutation_importance": (), "reliability": (), "run_settings_table": (), "runs_comparison": ("run_dirs",),
    "runs_table": ("metrics", "skip_unscored"), "signal_summary": (), "split_overview": (), "split_table": (),
    "strategy_comparison": (), "strategy_comparison_table": ("styled",), "trade_analytics": (),
    "trades": (), "trading_dashboard": ("end", "max_line_points", "start"), "training_batch_loss": (),
    "training_dashboard": (), "training_direction_detail": (), "training_health": (), "training_loss_terms": (),
    "trailing_move_table": ("raw_deltas", "trends"), "variance_analytics": ("raw_delta",),
}
# Where the base commit drew each view: {notebooks: views}, taken with views_by_notebook() on 88bf4ddc's build.py
# (CI checks out one commit, so the test cannot read it from git).
_BASE_WHERE_GROUPS = {
    "00": ("split_overview", "split_table"),
    "01": ("training_batch_loss",),
    "02": ("strategy_comparison", "strategy_comparison_table"),
    "03": ("signal_summary", "trades"),
    "04": ("calibration_comparison_table", "interval_coverage", "reliability", "run_settings_table"),
    "05": ("ablation_deltas", "runs_comparison", "runs_table"),
    "06": ("config_comparison", "control_panel_launcher", "control_panel_summary", "leaderboard"),
    "07": ("discovered_indicators", "discovered_table", "permutation_importance"),
    "08": ("long_run_progress", "long_run_results"),
    "09": ("candidate_blocks", "candidate_cells", "candidate_key_numbers", "candidate_overview"),
    "10": ("live_alarm_strip", "live_alarms", "live_baselines", "live_distributions", "live_gradients", "live_losses",
           "live_saturation", "live_status"),
    "01 04": ("alignment_table", "coherence_analytics", "confidence_analytics", "indicator_applied_periods",
              "magnitude_ordering_table", "trailing_move_table", "training_direction_detail"),
    "02 09": ("backtest_summary",),
    "01 04 07": ("indicator_family_periods",),
    "01 04 09": ("baseline_table", "classification_table", "delta_analytics", "delta_quality_table",
                 "direction_analytics", "eval_report_markdown", "indicator_evolution", "indicator_summary",
                 "training_health", "variance_analytics"),
    "02 03 09": ("trade_analytics", "trading_dashboard"),
    "01 04 08 09": ("training_dashboard", "training_loss_terms"),
}
BASE_WHERE = {view: set(nbs.split()) for nbs, views in _BASE_WHERE_GROUPS.items() for view in views}


# --------------------------------------------------------------------------- reading build.py
def _load_build(path=BUILD):
    spec = importlib.util.spec_from_file_location("notebook_build_for_figure_homes", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _call_name(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        inner = _call_name(node.value)
        return f"{inner}.{node.attr}" if inner else node.attr
    if isinstance(node, ast.Call):
        return _call_name(node.func) + "()"
    if isinstance(node, ast.Subscript):
        return _call_name(node.value) + "[]"
    return ""


def views_by_notebook(notebooks) -> tuple[dict, dict, list]:
    """({view: {notebook number}}, {view: {keyword}}, [unclassified (notebook, call)]) over the code cells."""
    where, kwargs, unknown = defaultdict(set), defaultdict(set), []
    for name, cells in notebooks.items():
        nb = name[:2]
        for kind, src, *_ in cells:
            if kind != "code":
                continue
            for node in ast.walk(ast.parse(src.strip("\n"))):
                if not isinstance(node, ast.Call):
                    continue
                call = _call_name(node.func)
                if call == "Visualizations.build":
                    assert node.args and isinstance(node.args[0], ast.Constant), f"{name}: a non-literal key"
                    views = (node.args[0].value,)
                elif call in ROUTES:
                    views = ROUTES[call]
                elif call in NOT_A_VIEW or call.endswith(NEUTRAL_SUFFIXES):
                    continue
                else:
                    unknown.append((name, call))
                    continue
                keys = {k.arg for k in node.keywords if k.arg}
                for view in views:
                    where[view].add(nb)
                    if len(views) == 1:          # a widget's keywords are not its figures' keywords
                        kwargs[view] |= keys
    return dict(where), dict(kwargs), unknown


@pytest.fixture(scope="module")
def inventory():
    return views_by_notebook(_load_build().NOTEBOOKS)


# --------------------------------------------------------------------------- tests
def test_every_call_in_a_generated_cell_is_classified(inventory):
    """A call that is neither a known route nor known to draw nothing must be classified here first."""
    _, _, unknown = inventory
    assert not unknown, f"classify these calls in ROUTES or NOT_A_VIEW: {unknown}"


def test_each_view_is_drawn_in_its_home_and_elsewhere_only_as_a_listed_exception(inventory):
    where, _, _ = inventory
    assert set(where) == set(HOMES), (sorted(set(where) - set(HOMES)), sorted(set(HOMES) - set(where)))
    problems = []
    for view, notebooks in sorted(where.items()):
        if HOMES[view] not in notebooks:
            problems.append(f"{view}: not drawn in its home {HOMES[view]} (drawn in {sorted(notebooks)})")
        for nb in sorted(notebooks - {HOMES[view]}):
            if (nb, view) not in EXCEPTIONS:
                problems.append(f"{view}: drawn in {nb} as well as its home {HOMES[view]}")
    assert not problems, problems


def test_every_exception_is_still_needed_and_has_a_reason(inventory):
    where, _, _ = inventory
    for (nb, view), reason in EXCEPTIONS.items():
        assert nb in where.get(view, set()), f"stale exception: {view} is no longer drawn in {nb}"
        assert nb != HOMES[view] and len(reason) > 40, (nb, view)


def test_no_view_of_the_base_commit_is_lost_or_drawn_with_fewer_arguments(inventory):
    """NT-045 (3) and D-014: every view the base commit's notebooks drew is still drawn somewhere, with at least
    the keyword arguments it had (the arguments carry its metrics, horizons, applied periods and bands)."""
    where, kwargs, _ = inventory
    lost = sorted(set(BASE_VIEWS) - set(where))
    assert not lost, f"views lost since the base commit: {lost}"
    thinner = {v: sorted(set(k) - kwargs.get(v, set())) for v, k in BASE_VIEWS.items() if set(k) - kwargs.get(v, set())}
    assert not thinner, f"views drawn with fewer keyword arguments than at the base commit: {thinner}"


def test_the_routes_catch_a_figure_drawn_through_each_kind_of_route():
    """The classifier sees a registry key, a figure function, a session method and a widget, and refuses an
    unknown helper."""
    cells = {
        "71_a": [("code", 'Visualizations.build("direction_analytics", test, cfg).show()')],
        "72_b": [("code", "indicator_applied_periods(applied, cfg).show()\nsession.direction_figure().show()")],
        "73_c": [("code", "display(explorer.widget())\nfig = new_helper(run_dir)\nfig.show()")],
    }
    where, _, unknown = views_by_notebook(cells)
    assert where["direction_analytics"] == {"71"}
    assert where["indicator_applied_periods"] == where["training_direction_detail"] == {"72"}
    assert where["trading_dashboard"] == where["trade_analytics"] == {"73"}
    assert unknown == [("73_c", "new_helper")]


def gave_up(base_where, where) -> dict:
    """{(notebook, home notebook): [views]}: each view a notebook drew at the base commit and draws no longer,
    under the notebook that is its home now."""
    out = defaultdict(list)
    for view, before in sorted(base_where.items()):
        for nb in sorted(before - where.get(view, set())):
            out[(nb, HOMES.get(view, "?"))].append(view)
    return dict(out)


def missing_links(notebooks, base_where, where) -> list:
    """One sentence per notebook that gave up a view and has no markdown link to the notebook that draws it now."""
    names = {name[:2]: name for name in notebooks}
    problems = []
    for (nb, home), views in sorted(gave_up(base_where, where).items()):          # by notebook, then home
        text = "\n".join(src for kind, src, *_ in notebooks[names[nb]] if kind == "md")
        target = f"{names.get(home, home)}.ipynb"
        if f"]({target})" not in text:
            problems.append(f"notebook {names[nb]} gave up {', '.join(views)} (now drawn in {names.get(home, home)}) "
                            f"but its markdown has no link to {target}")
    return problems


def test_the_base_inventory_is_one_inventory():
    assert set(BASE_WHERE) == set(BASE_VIEWS)


def test_a_notebook_that_gave_up_a_view_links_to_its_home(inventory):
    """NT-045 (2): every notebook that stopped drawing a view since the base commit links to the view's home, the
    pairs derived from what moved (BASE_WHERE against the generator's cells now)."""
    where, _, _ = inventory
    moved = gave_up(BASE_WHERE, where)
    assert {pair for pair in moved} >= {("01", "04"), ("01", "07"), ("04", "07"), ("03", "02")}
    problems = missing_links(_load_build().NOTEBOOKS, BASE_WHERE, where)
    assert not problems, "\n".join(problems)


def test_the_link_check_names_the_notebook_without_its_link():
    notebooks = {"01_a": [("md", "see [02 - B](02_b.ipynb)")], "02_b": [("md", "no link")],
                 "03_c": [("md", "nothing")]}
    base = {"view_x": {"01", "03"}, "view_y": {"02"}}
    homes = dict(HOMES, view_x="02", view_y="03")
    where = {"view_x": {"02"}, "view_y": {"03"}}
    old = dict(HOMES)
    HOMES.clear()
    HOMES.update(homes)
    try:
        problems = missing_links(notebooks, base, where)
    finally:
        HOMES.clear()
        HOMES.update(old)
    assert problems == ["notebook 02_b gave up view_y (now drawn in 03_c) but its markdown has no link to 03_c.ipynb",
                        "notebook 03_c gave up view_x (now drawn in 02_b) but its markdown has no link to 02_b.ipynb"]


# --------------------------------------------------------------------------- notebook 04's training record
class _Shown:
    def __init__(self, log, key):
        self.log, self.key = log, key

    def show(self):
        self.log.append(("show", self.key))


def _run_04_record_cell(tmp_path, run_dir_param, with_metrics=True):
    """Run 04's training-record cell, as generated, with stubs for what it draws; returns the calls it made."""
    build = _load_build()
    (cell,) = [src for kind, src, *_ in build.NOTEBOOKS["04_diagnostics"]
               if kind == "code" and "training_health_html" in src and "import" not in src]
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    if with_metrics:
        (run_dir / "metrics.jsonl").write_text("{}\n", encoding="utf-8")
    log = []
    viz = type("V", (), {"build": staticmethod(lambda key, *a, **k: (log.append(("build", key)), _Shown(log, key))[1])})
    namespace = {
        "RUN_DIR": run_dir_param, "run_dir": run_dir, "cfg": object(), "Visualizations": viz,
        "display": lambda obj: log.append(("display", obj)),
        "Markdown": lambda text: ("markdown", text), "HTML": lambda text: ("html", text),
        "training_health_html": lambda metrics, cfg: (log.append(("health", metrics.name)), "<div>tiles</div>")[1],
    }
    exec(compile(cell, "04_training_record", "exec"), namespace)
    return log


def test_04_draws_the_training_record_only_for_a_run_the_reader_names(tmp_path):
    """The default (RUN_DIR None: the newest run, which 01 trained) prints one line linking to 01 and draws
    nothing; a named run gets its health tiles and the three training figures, each shown once."""
    log = _run_04_record_cell(tmp_path / "default", None)
    assert len(log) == 1 and log[0][0] == "display" and log[0][1][0] == "markdown"
    assert "](01_train_and_monitor.ipynb)" in log[0][1][1]

    log = _run_04_record_cell(tmp_path / "named", str(tmp_path / "named" / "run"))
    assert log == [("health", "metrics.jsonl"), ("display", ("html", "<div>tiles</div>")),
                   ("build", "training_dashboard"), ("show", "training_dashboard"),
                   ("build", "training_direction_detail"), ("show", "training_direction_detail"),
                   ("build", "training_loss_terms"), ("show", "training_loss_terms")]

    log = _run_04_record_cell(tmp_path / "no_metrics", str(tmp_path / "no_metrics" / "run"), with_metrics=False)
    assert len(log) == 1 and log[0][1][0] == "markdown" and "no metrics.jsonl" in log[0][1][1]
