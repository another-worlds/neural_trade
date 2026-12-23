"""Notebooks are thin (plan B17): no def/class/lambda in cells; saved with the outputs of a real run
(D-013); all of them execute end to end (the slow test runs them on synthetic bars in a temp folder)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NOTEBOOKS = sorted(NB_DIR.glob("*.ipynb"))
REPO = NB_DIR.parent


def _code_cells(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    return nb, [("".join(c["source"]), c) for c in nb["cells"] if c["cell_type"] == "code"]


def test_the_notebooks_exist_and_the_old_ones_are_gone():
    assert [p.name for p in NOTEBOOKS] == ["00_data_and_splits.ipynb", "01_train_and_monitor.ipynb",
                                           "02_backtest.ipynb", "03_signals_and_trades.ipynb",
                                           "04_diagnostics.ipynb", "05_compare_runs.ipynb",
                                           "06_control_panel.ipynb", "07_discovered_indicators.ipynb", "08_long_run.ipynb",
                                           "09_candidate_run.ipynb", "10_live_training_panel.ipynb"]
    for old in ("inference.ipynb", "trade.ipynb", "diagnostics.ipynb", "cfg.ipynb"):
        assert not (REPO / old).exists(), old


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_no_function_or_class_definitions(path):
    _, cells = _code_cells(path)
    for src, _ in cells:
        tree = ast.parse(src)
        defs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                                                             ast.Lambda))]
        assert not defs, f"{path.name}: move {type(defs[0]).__name__} into neural_trade"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_parameters_come_first_and_no_saved_output_is_an_error(path):
    """Notebooks are committed with the outputs of their last real run (so they can be read without
    running them); none of those outputs may be an error."""
    nb, cells = _code_cells(path)
    assert "parameters" in cells[0][1].get("metadata", {}).get("tags", [])
    errors = [o for _, c in cells for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors, f"{path.name} was saved with an error output: {errors[0].get('ename')}"


def _kernel_pythonpath() -> str:
    """PYTHONPATH that makes the kernel import THIS checkout's src/ (as scripts/notebooks/execute.py
    does): the editable install points at the main checkout, so without it a worktree's slow test
    would silently execute another checkout's code."""
    import os

    src = str(REPO / "src")
    return os.pathsep.join([src] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != src])


def parameter_names(nb) -> set:
    """The names the notebook's parameters cell (its first code cell, tagged ``parameters``) assigns."""
    first = next(c for c in nb["cells"] if c["cell_type"] == "code")
    assert "parameters" in first.get("metadata", {}).get("tags", []), "the first code cell is not the parameters cell"
    src = first["source"] if isinstance(first["source"], str) else "".join(first["source"])
    names = set()
    for stmt in ast.parse(src).body:
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(stmt, ast.AnnAssign) else []
        names |= {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    return names


def _check_parameters(path, nb, params) -> None:
    """A parameter the notebook does not have would be set and then ignored (NT-138: 02 got RANDOM_SEEDS and 03
    WINDOW, which neither has), so the test would not run what it claims to."""
    unknown = sorted(set(params) - parameter_names(nb))
    assert not unknown, (f"{Path(path).name} has no parameter {', '.join(unknown)}; "
                         f"its parameters are {', '.join(sorted(parameter_names(nb)))}")


def _plan(tmp_path) -> dict:
    """{notebook file name: the parameters the slow test passes it}."""
    csv, runs = tmp_path / "bars.csv", tmp_path / "runs"
    common = {"CSV_PATH": str(csv), "RUNS_DIR": str(runs)}
    small = {"MAX_SEQUENCE_COUNT": 1500, "BATCH_SIZE": 32}
    return {
        "00_data_and_splits.ipynb": {"CSV_PATH": str(csv), "CONFIG_PATH": str(REPO / "configs" / "default.yaml"),
                                     "OVERRIDES": small},
        "01_train_and_monitor.ipynb": {**common, "CONFIG_PATH": str(REPO / "configs" / "default.yaml"), "EPOCHS": 1,
                                       "CALIBRATE_LOSS_WEIGHTS": False,
                                       "OVERRIDES": {**small, "CALLBACKS": ["early_stopping", "model_checkpoint"]}},
        "02_backtest.ipynb": common,
        "03_signals_and_trades.ipynb": {**common, "BARS": 300},
        "04_diagnostics.ipynb": common,
        "05_compare_runs.ipynb": {"RUNS_GLOB": str(runs / "*"), "ABLATION_DIR": str(tmp_path / "none")},
        # 06 on a store with no sweep: executing it starts nothing
        "06_control_panel.ipynb": {"STORE": str(tmp_path / "panel_store"),
                                   "SPECS_DIR": str(REPO / "configs" / "scenarios"),
                                   "COMPARES_DIR": str(REPO / "configs" / "compares")},
        "07_discovered_indicators.ipynb": common,
        # 08 with LAUNCH False starts nothing
        "08_long_run.ipynb": {"ROOT": str(REPO), "STORE": str(runs), "LAUNCH": False},
    }


def test_the_slow_test_passes_only_parameters_the_notebooks_have(tmp_path):
    """NT-138 (4), without executing anything: every parameter the slow test passes is one its notebook's
    parameters cell assigns."""
    for name, params in _plan(tmp_path).items():
        _check_parameters(NB_DIR / name, json.loads((NB_DIR / name).read_text(encoding="utf-8")), params)


@pytest.mark.parametrize("name, params, unknown", [("02_backtest.ipynb", {"RANDOM_SEEDS": 3}, "RANDOM_SEEDS"),
                                                   ("03_signals_and_trades.ipynb", {"WINDOW": 300}, "WINDOW")])
def test_an_unknown_parameter_is_refused_with_the_notebooks_own_names(name, params, unknown):
    nb = json.loads((NB_DIR / name).read_text(encoding="utf-8"))
    with pytest.raises(AssertionError, match=f"has no parameter {unknown}; its parameters are .*RUNS_DIR"):
        _check_parameters(NB_DIR / name, nb, params)


def _run(path, params, tmp_path):
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(str(path), as_version=4)
    _check_parameters(path, nb, params)
    first = next(c for c in nb.cells if c.cell_type == "code")
    first.source += "\n" + "\n".join(f"{k} = {v!r}" for k, v in params.items())
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}).execute()
    return nb


@pytest.mark.slow
@pytest.mark.notebook
def test_all_notebooks_execute(tmp_path, synthetic_bars, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("PYTHONPATH", _kernel_pythonpath())
    csv = tmp_path / "bars.csv"
    synthetic_bars.to_csv(csv, index=False)
    runs = tmp_path / "runs"
    plan = _plan(tmp_path)
    for name in ("00_data_and_splits.ipynb", "01_train_and_monitor.ipynb"):
        _run(NB_DIR / name, plan[name], tmp_path)
    (run_dir,) = [p for p in runs.iterdir() if (p / "artifacts").is_dir()]
    assert (run_dir / "eval_report_test.json").exists()
    for name in ("02_backtest.ipynb", "03_signals_and_trades.ipynb", "04_diagnostics.ipynb", "05_compare_runs.ipynb"):
        _run(NB_DIR / name, plan[name], tmp_path)
    # 06 on a store with no sweep: executing it starts nothing, says so, and leaves no sweep or scenario behind
    nb = _run(NB_DIR / "06_control_panel.ipynb", plan["06_control_panel.ipynb"], tmp_path)
    text = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))
    assert "executing this notebook starts nothing" in text
    assert not (tmp_path / "panel_store" / "sweeps").exists() and not (tmp_path / "panel_store" / "scenarios").exists()
    nb = _run(NB_DIR / "07_discovered_indicators.ipynb", plan["07_discovered_indicators.ipynb"], tmp_path)
    titles = [o["data"]["application/vnd.plotly.v1+json"]["layout"]["title"]["text"] for c in nb.cells
              if c.cell_type == "code" for o in c.get("outputs", []) if "application/vnd.plotly.v1+json" in o.get("data", {})]
    # NT-048: the price view, the learned periods of every family and the permutation importance; NT-045: 07 is the
    # home of every indicator figure, so the base periods and the applied periods moved here from 01 and 04
    assert len(titles) == 5 and titles[0].startswith("<b>Discovered indicators"), titles
    assert any("Learned indicator periods (base values)" in t for t in titles[1:])
    assert any("Learned indicator periods, every family" in t for t in titles[1:])
    assert any("Applied indicator periods" in t for t in titles[1:])
    assert any("Indicator permutation importance" in t for t in titles[1:])
    # 08 with LAUNCH False starts nothing and shows the state of a scenario that has no run in this store
    nb = _run(NB_DIR / "08_long_run.ipynb", plan["08_long_run.ipynb"], tmp_path)
    text = "".join(o.get("text", "") + o.get("data", {}).get("text/plain", "") for c in nb.cells
                   if c.cell_type == "code" for o in c.get("outputs", []))
    assert "nothing started" in text and "NOT STARTED" in text and "no scored cell yet" in text
    assert not (runs / "scenarios" / "long_360d").exists()


def _saved_training_dashboards():
    """(notebook, cell index, figure JSON) of every saved 'Training dashboard' output."""
    for path in (NB_DIR / "01_train_and_monitor.ipynb",):
        nb = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(nb["cells"]):
            for out in cell.get("outputs", []):
                fig = out.get("data", {}).get("application/vnd.plotly.v1+json")
                if fig and fig["layout"].get("title", {}).get("text", "").startswith("<b>Training dashboard</b>"):
                    yield path.name, i, fig


def test_saved_training_dashboards_mark_each_chance_band_edge_in_its_horizon_colour():
    """Final check, round 2: the saved outputs of 01 cell 7 and 04 cell 4 still showed the old dashboard (since
    NT-045 the training dashboard's home is 01 alone).
    Its MCC and balanced-accuracy panels shaded three neutral tiers with no horizon edges, and its subtitle
    broke 'dashed = each / horizon's limit' across two lines. In every saved dashboard, each edge of a
    shaded chance range must now be a dashed line in a horizon colour (a one-sided range's 0 excepted)."""
    from neural_trade.visualization import theme as T

    horizon_hex = set(T.HORIZON_COLORS.values())
    found = {}
    for name, cell, fig in _saved_training_dashboards():
        found.setdefault(name, []).append(cell)
        shapes = fig["layout"].get("shapes", [])
        rects = [s for s in shapes if s.get("type") == "rect"]
        dashed = {(s["yref"], round(s["y0"], 6)) for s in shapes
                  if s.get("type") == "line" and s.get("line", {}).get("color") in horizon_hex
                  and s.get("line", {}).get("dash") == "dash" and s["y0"] == s["y1"]}
        edges = {(s["yref"], round(y, 6)) for s in rects for y in (s["y0"], s["y1"]) if y != 0}
        assert edges <= dashed, (name, cell, sorted(edges - dashed))
        lines = fig["layout"]["title"]["text"].replace("</span>", "").split("<br>")
        if rects:   # a run with too small a validation block has no chance range and no such phrase
            assert any("dashed = each horizon's limit, in its colour" in ln for ln in lines), (name, cell, lines[-2:])
    assert set(found) == {"01_train_and_monitor.ipynb"}, found


def test_the_notebook_kernel_imports_this_checkouts_src():
    import os

    first = _kernel_pythonpath().split(os.pathsep)[0]
    assert Path(first) == REPO / "src"
