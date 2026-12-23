"""Notebook tooling (scripts/notebooks): the committed notebooks are exactly what build.py generates, and
check.py flags each problem it exists for. These tests only read files and write files in tmp_path (the
largest just over check.py's 5 MB limit), and execute nothing."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "scripts" / "notebooks"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"notebook_tooling_{name}", TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module   # dataclasses resolve their annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def build():
    return _load("build")


@pytest.fixture(scope="module")
def check():
    pytest.importorskip("plotly")
    return _load("check")


# --------------------------------------------------------------------------- build.py: anti-drift


def test_committed_notebooks_are_what_build_py_generates(build):
    """Cell types, sources and tags of every committed notebook equal build.py's (outputs are not
    compared). A failure means a notebook was edited by hand: move the edit into
    scripts/notebooks/build.py and rebuild."""
    assert build.drift() == []


def test_build_out_writes_valid_notebooks_that_match_the_committed_sources(build, tmp_path, capsys):
    assert build.main(["--out", str(tmp_path), "00", "05_compare_runs"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["00_data_and_splits.ipynb", "05_compare_runs.ipynb"]
    for path in tmp_path.iterdir():
        book = nbformat.read(str(path), as_version=4)
        nbformat.validate(book)
        committed = json.loads((REPO / "notebooks" / path.name).read_text(encoding="utf-8"))
        assert build.cell_sources(book) == build.cell_sources(committed)
        assert b"\r\n" not in path.read_bytes()   # LF, like the repository
        assert [c["id"] for c in book.cells] == [f"cell-{i:02d}" for i in range(len(book.cells))]
    assert build.main(["--check", "--out", str(tmp_path), "00", "05"]) == 0
    assert "notebooks match build.py" in capsys.readouterr().out


def test_drift_names_a_hand_edited_cell_and_a_missing_notebook(build, tmp_path, capsys):
    build.main(["--out", str(tmp_path), "05"])
    path = tmp_path / "05_compare_runs.ipynb"
    book = json.loads(path.read_text(encoding="utf-8"))
    book["cells"][1]["source"] = "RUNS_GLOB = 'edited in Jupyter'"
    path.write_text(json.dumps(book), encoding="utf-8")
    assert build.drift(tmp_path, ["05"]) == ["05_compare_runs: 6 cells saved, 6 generated; first difference at cell 1"]
    assert build.drift(tmp_path, ["00"]) == [f"00_data_and_splits: missing from {tmp_path}"]
    assert build.main(["--check", "--out", str(tmp_path), "05"]) == 1
    assert "DRIFT 05_compare_runs" in capsys.readouterr().out


def test_unknown_or_ambiguous_names_are_refused_before_anything_is_written(build, tmp_path):
    for bad in ("0", "99_nope"):
        with pytest.raises(SystemExit):
            build.main(["--out", str(tmp_path), bad])
    assert not any(tmp_path.iterdir())


# --------------------------------------------------------------------------- check.py


def _synthetic(tmp_path, *, error=False, stderr=False, empty=False, unexecuted=False) -> Path:
    """A one-figure notebook saved as if executed. Each flag adds one problem check.py must flag."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1]), row=1, col=1)
    if not empty:
        fig.add_trace(go.Scatter(x=[0, 1], y=[1, 0]), row=1, col=2)
    fig.update_layout(title="<b>Synthetic</b>")
    cell = nbformat.v4.new_code_cell("import plotly.graph_objects as go\nfig = go.Figure()\nfig.show()",
                                     execution_count=None if unexecuted else 1)
    cell.outputs = [nbformat.v4.new_output("display_data", data={"application/vnd.plotly.v1+json":
                                                                 json.loads(fig.to_json())})]
    if stderr:
        cell.outputs.append(nbformat.v4.new_output("stream", name="stderr", text="UserWarning: something\n"))
    if error:
        cell.outputs.append(nbformat.v4.new_output("error", ename="ValueError", evalue="boom", traceback=[]))
    book = nbformat.v4.new_notebook()
    book.cells = [nbformat.v4.new_markdown_cell("# synthetic"), cell]
    path = tmp_path / "synthetic.ipynb"
    nbformat.write(book, str(path))
    return path


def test_check_passes_a_clean_notebook(check, tmp_path, capsys):
    path = _synthetic(tmp_path)
    report = check.check_notebook(path)
    assert report.ok and len(report.figures) == 1 and report.figures[0].title == "Synthetic"
    assert check.main([str(path)]) == 0
    assert "all clean" in capsys.readouterr().out


def test_check_flags_an_error_output_and_an_empty_panel(check, tmp_path, capsys):
    path = _synthetic(tmp_path, error=True, empty=True)
    report = check.check_notebook(path)
    assert report.errors == [(1, "ValueError: boom")]
    assert [f.empty for f in report.empty] == [["y2"]]
    assert not report.ok
    assert check.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "[1] ERROR ValueError: boom" in out and "EMPTY PANEL" in out and "FAIL in synthetic.ipynb" in out


@pytest.mark.parametrize("problem", ["error", "stderr", "empty", "unexecuted"])
def test_check_fails_on_each_problem_alone(check, tmp_path, problem):
    assert check.main([str(_synthetic(tmp_path, **{problem: True}))]) == 1


def _sized(tmp_path, name: str, size: int) -> Path:
    """The clean synthetic notebook plus one markdown cell of padding, exactly `size` bytes on disk."""
    book = nbformat.read(str(_synthetic(tmp_path)), as_version=4)
    book.cells.append(nbformat.v4.new_markdown_cell("x"))
    path = tmp_path / f"{name}.ipynb"
    nbformat.write(book, str(path))
    book.cells[-1].source = "x" * (1 + size - path.stat().st_size)   # one ASCII character = one byte
    nbformat.write(book, str(path))
    assert path.stat().st_size == size
    return path


def test_check_size_limit_is_5_decimal_mb(check):
    """D-013's per-notebook limit, in the decimal MB that check.py prints (size / 1e6)."""
    assert check.MAX_BYTES == 5_000_000


def test_check_passes_a_notebook_under_or_at_the_size_limit(check, tmp_path, capsys):
    for name, size in (("under_limit", check.MAX_BYTES - 1), ("at_limit", check.MAX_BYTES)):
        path = _sized(tmp_path, name, size)
        report = check.check_notebook(path)
        assert report.ok and not report.too_large, name
        assert check.main([str(path)]) == 0
        out = capsys.readouterr().out
        assert "TOO LARGE" not in out and "all clean" in out and "too_large=0  OK" in out


def test_check_fails_a_notebook_over_the_size_limit_and_names_it(check, tmp_path, capsys):
    under = _sized(tmp_path, "under_limit", check.MAX_BYTES - 1)
    over = _sized(tmp_path, "over_limit", check.MAX_BYTES + 1)
    report = check.check_notebook(over)
    assert report.too_large and not report.ok
    assert not (report.errors or report.stderr or report.empty or report.unexecuted)   # the size alone fails it

    assert check.main([str(under), str(over)]) == 1
    out = capsys.readouterr().out
    assert "==== over_limit.ipynb  5.0 MB  <-- TOO LARGE: 5,000,001 bytes, limit 5,000,000 (D-013)" in out
    assert "too_large=1  FAIL" in out
    assert out.splitlines()[-1] == "2 notebook(s), 2 figures: FAIL in over_limit.ipynb"   # only the big one


def _with_widget_state(tmp_path, outputs, name="widgets"):
    """The clean synthetic notebook plus a saved widget state holding one Output widget with ``outputs`` (what a
    button callback or a background thread writes: it is in no cell's outputs)."""
    book = nbformat.read(str(_synthetic(tmp_path)), as_version=4)
    book.metadata["widgets"] = {"application/vnd.jupyter.widget-state+json": {
        "version_major": 2, "version_minor": 0,
        "state": {"0123456789abcdef": {"model_name": "OutputModel", "model_module": "@jupyter-widgets/output",
                                       "state": {"outputs": outputs}},
                  "fedcba9876543210": {"model_name": "HTMLModel", "state": {"value": "<b>no outputs here</b>"}}}}}
    path = tmp_path / f"{name}.ipynb"
    nbformat.write(book, str(path))
    return path


def _plotly_output(empty=False):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=1, cols=2) if empty else go.Figure()
    fig.add_scatter(x=[1, 2], y=[1, 2], row=1, col=1) if empty else fig.add_scatter(x=[1, 2], y=[1, 2])
    fig.update_layout(title_text="Widget figure")
    return {"output_type": "display_data", "metadata": {}, "data": {"application/vnd.plotly.v1+json": json.loads(fig.to_json())}}


def test_check_reads_the_outputs_held_in_widget_state_and_passes_a_clean_one(check, tmp_path, capsys):
    path = _with_widget_state(tmp_path, [{"output_type": "stream", "name": "stdout", "text": "fine" + chr(10)}, _plotly_output()])
    report = check.check_notebook(path)
    assert report.ok and [f.title for f in report.figures] == ["Synthetic", "Widget figure"]
    assert str(report.figures[1].cell).startswith("widget 01234567")
    assert check.main([str(path)]) == 0 and "widget 01234567" in capsys.readouterr().out


@pytest.mark.parametrize("bad", ["error", "stderr", "empty"])
def test_check_fails_on_an_error_stderr_or_empty_panel_inside_a_widget(check, tmp_path, capsys, bad):
    outs = {"error": [{"output_type": "error", "ename": "RuntimeError", "evalue": "sweep exploded", "traceback": []}],
            "stderr": [{"output_type": "stream", "name": "stderr", "text": "Traceback (most recent call last)" + chr(10)}],
            "empty": [_plotly_output(empty=True)]}[bad]
    path = _with_widget_state(tmp_path, outs, name=f"bad_{bad}")
    report = check.check_notebook(path)
    assert not report.ok
    assert (report.errors or report.stderr or report.empty)
    assert check.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "widget 01234567" in out and "FAIL in" in out


def test_check_without_saved_widget_state_reads_cells_only(check, tmp_path):
    assert check.widget_outputs(json.loads(_synthetic(tmp_path).read_text(encoding="utf-8"))) == []


def test_committed_notebooks_pass_check(check, capsys):
    """The committed notebooks were saved clean: no error, no stderr, no empty panel, no unexecuted cell,
    none over the 5 MB limit."""
    assert check.main([]) == 0, capsys.readouterr().out


# --------------------------------------------------------------------------- check.py: missing figures (NT-138) and unbound names (NT-343)
def _figure_cells(tmp_path, cells, name="figs") -> Path:
    """A notebook of executed code cells, each ``(source, number of saved plotly figures, error)``."""
    book = nbformat.v4.new_notebook()
    book.cells = [nbformat.v4.new_markdown_cell("# figures")]
    for k, (src, n_figs, error) in enumerate(cells, start=1):
        cell = nbformat.v4.new_code_cell(src, execution_count=k)
        cell.outputs = [nbformat.from_dict(_plotly_output()) for _ in range(n_figs)]
        if error:
            cell.outputs.append(nbformat.v4.new_output("error", ename="ValueError", evalue="boom", traceback=[]))
        book.cells.append(cell)
    path = tmp_path / f"{name}.ipynb"
    nbformat.write(book, str(path))
    return path


PRELUDE = "import plotly.graph_objects as go\nfig = other = go.Figure()\nflag = False\n"


@pytest.mark.parametrize("src, want", [
    ("fig.show()", 1),
    ("fig.show()\nother.show()\nprint(1)", 2),
    ("with open('x') as fh:\n    fig.show()", 1),
    ("if flag:\n    fig.show()", 0),                            # may show none
    ("for _ in range(3):\n    fig.show()", 0),                  # may show several
    ("try:\n    fig.show()\nexcept Exception:\n    pass", 0),
    ("def f():\n    fig.show()", 0),
    ("fig.show() if flag else print('none')", 0),
    ("x = fig.show()", 0),                                       # not a bare call: not counted
    ("%time fig.show()", 0),
    ("def broken(:", 0),
])
def test_sure_shows_counts_only_the_calls_that_surely_run_once(check, src, want):
    assert check.sure_shows(src) == want


def test_a_cell_that_shows_more_figures_than_it_saved_fails_and_says_how_many(check, tmp_path, capsys):
    path = _figure_cells(tmp_path, [(PRELUDE, 0, False), ("fig.show()\nother.show()", 1, False),
                                    ("fig.show()", 1, False), ("if flag:\n    fig.show()", 0, False)])
    report = check.check_notebook(path)
    assert report.missing_figures == [(2, 2, 1)] and not report.ok
    assert check.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "[2] MISSING FIGURE: its code shows 2 figures, 1 saved" in out and "missing_figures=1" in out


def test_a_cell_with_all_its_figures_passes(check, tmp_path):
    path = _figure_cells(tmp_path, [(PRELUDE, 0, False), ("fig.show()\nother.show()", 2, False),
                                    ("fig.show()", 3, False)])                       # more saved is fine
    report = check.check_notebook(path)
    assert report.ok and report.missing_figures == []


def test_a_figure_saved_as_an_image_counts(check, tmp_path):
    """A figure a cell saved as ``image/png`` (matplotlib, a static plotly renderer) counts like a plotly output;
    a plain text output does not (QA of NT-462, mutation Q11)."""
    path = _figure_cells(tmp_path, [(PRELUDE, 0, False), ("fig.show()\nother.show()", 1, False)])
    book = nbformat.read(str(path), as_version=4)
    book.cells[2].outputs.append(nbformat.v4.new_output("display_data", data={"image/png": "iVBORw0KGgo="}))
    nbformat.write(book, str(path))
    assert check.check_notebook(path).missing_figures == []
    book.cells[2].outputs[-1] = nbformat.v4.new_output("display_data", data={"text/plain": "<Figure>"})
    nbformat.write(book, str(path))
    assert [m[0] for m in check.check_notebook(path).missing_figures] == [2]


def test_a_cell_that_ended_in_an_error_is_reported_once(check, tmp_path):
    path = _figure_cells(tmp_path, [(PRELUDE, 0, False), ("fig.show()\nother.show()", 0, True)])
    report = check.check_notebook(path)
    assert report.errors == [(2, "ValueError: boom")] and report.missing_figures == []


def test_an_unexecuted_cell_is_reported_once(check, tmp_path):
    path = _figure_cells(tmp_path, [(PRELUDE, 0, False), ("fig.show()", 0, False)])
    book = nbformat.read(str(path), as_version=4)
    book.cells[2].execution_count = None
    nbformat.write(book, str(path))
    report = check.check_notebook(path)
    assert report.unexecuted == [2] and report.missing_figures == []


def test_a_name_no_earlier_cell_binds_fails_the_check(check, tmp_path, capsys):
    path = _figure_cells(tmp_path, [("print(later)", 0, False), ("later = 1", 0, False)])
    report = check.check_notebook(path)
    assert [(u.cell, u.line, u.name) for u in report.unbound] == [(1, 1, "later")] and not report.ok
    assert check.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "[1] UNBOUND NAME 'later' at line 1: no earlier cell binds it" in out and "unbound=1" in out


def test_check_flags_nt309s_original_notebook_04_cell(check, tmp_path):
    """The fixture of tests/test_notebook_names.py saved as a notebook: check.py names the missing import."""
    doc = json.loads((REPO / "tests" / "fixtures" / "nt309_nb04_cells.json").read_text(encoding="utf-8"))
    book = nbformat.v4.new_notebook()
    for c in doc["cells"]:
        while len(book.cells) < c["cell"]:
            book.cells.append(nbformat.v4.new_markdown_cell("text"))
        book.cells.append(nbformat.v4.new_code_cell(c["source"], execution_count=c["cell"]))
    path = tmp_path / "04_old.ipynb"
    nbformat.write(book, str(path))
    assert [(u.cell, u.name) for u in check.check_notebook(path).unbound] == [(6, "attach_reference_context")]
