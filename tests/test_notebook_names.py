"""NT-343: names a notebook reads before it binds them (scripts/notebooks/notebook_names.py). The walk runs over what
build.py generates today for every notebook, over NT-309's original cell of notebook 04 (a fixture: the call of
``attach_reference_context`` without its import), and over small cases that pin the scoping rules. Nothing is
executed."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "scripts" / "notebooks"
FIXTURE = REPO / "tests" / "fixtures" / "nt309_nb04_cells.json"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"notebook_tooling_{name}", TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module   # dataclasses resolve their annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def nn():
    return _load("notebook_names")


@pytest.fixture(scope="module")
def build():
    pytest.importorskip("nbformat")
    return _load("build")


def _names(nn, *cells):
    return [(u.cell, u.line, u.name) for u in nn.undefined_names(list(enumerate(cells)))]


# --------------------------------------------------------------------------- the generator and the fixture
def test_every_generated_notebook_reads_only_bound_names(nn, build):
    books = build.build()
    assert len(books) == len(build.NOTEBOOKS) >= 11
    found = {name: [str(u) for u in nn.undefined_names(nn.code_cells(book))] for name, book in books.items()}
    assert found == {name: [] for name in books}


def _fixture_cells():
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return [(c["cell"], c["source"]) for c in doc["cells"]]


def test_nt309s_original_notebook_04_cell_is_caught(nn):
    found = nn.undefined_names(_fixture_cells())
    assert [(u.cell, u.line, u.name) for u in found] == [(6, 8, "attach_reference_context")]
    assert str(found[0]) == "cell 6 line 8: attach_reference_context"


def test_nt309s_cell_passes_once_the_import_is_there(nn):
    cells = _fixture_cells()
    fixed = [(k, src.replace("import BaselineSet\n", "import BaselineSet, attach_reference_context\n"))
             for k, src in cells]
    assert fixed != cells
    assert nn.undefined_names(fixed) == []


# --------------------------------------------------------------------------- module level runs in cell order
def test_a_name_bound_in_a_later_cell_is_reported_with_its_cell_and_line(nn):
    assert _names(nn, "x = 1", "print(x)\nprint(y)", "y = 2") == [(1, 2, "y")]


def test_del_unbinds_and_annotations_alone_bind_nothing(nn):
    assert _names(nn, "x = 1\ndel x", "x") == [(1, 1, "x")]
    assert _names(nn, "n: int", "n") == [(1, 1, "n")]
    assert _names(nn, "total += 1") == [(0, 1, "total")]


def test_builtins_and_the_kernels_names_are_known(nn):
    assert _names(nn, "print(len([1]), display, get_ipython(), In, Out, _)") == []
    assert "display" in nn.KERNEL_NAMES and "print" in nn.BUILTIN_NAMES


# --------------------------------------------------------------------------- functions run when called
def test_a_function_body_may_read_a_name_bound_in_any_cell(nn):
    assert _names(nn, "def f():\n    return later + 1", "later = 2\nf()") == []
    assert _names(nn, "g = lambda: later", "later = 1") == []


def test_a_function_body_still_needs_a_binding_somewhere(nn):
    assert _names(nn, "def f(a, *b, c=1, **d):\n    return a, b, c, d, local, nowhere\n    local = 1") == [
        (0, 2, "nowhere")]


def test_decorators_defaults_and_annotations_run_at_definition(nn):
    assert _names(nn, "@deco\ndef f(x=default) -> Ret:\n    pass", "deco = default = Ret = None") == [
        (0, 1, "deco"), (0, 2, "default"), (0, 2, "Ret")]
    assert _names(nn, "h = lambda v=dflt: v", "dflt = 1") == [(0, 1, "dflt")]


def test_a_nested_function_sees_its_enclosing_functions_locals(nn):
    assert _names(nn, "def outer(p):\n    q = 1\n    def inner():\n        return p + q\n    return inner") == []


def test_a_global_declaration_that_a_function_assigns_binds_at_module_level(nn):
    assert _names(nn, "def setup():\n    global G\n    G = 1", "def use():\n    return G") == []


# --------------------------------------------------------------------------- comprehensions, handlers, with, loops
def test_comprehension_variables_stay_inside_and_walrus_leaks_out(nn):
    assert _names(nn, "sq = [i * i for i in range(3)]", "i") == [(1, 1, "i")]
    assert _names(nn, "pairs = [(a, b) for a in range(2) for b in range(a)]") == []
    assert _names(nn, "big = [y for v in range(3) if (y := v * 2)]", "y") == []
    assert _names(nn, "d = {k: v for k, v in later.items()}", "later = {}") == [(0, 1, "later")]


def test_except_as_is_bound_only_in_its_handler_and_with_as_is_bound(nn):
    src = "try:\n    pass\nexcept ValueError as err:\n    print(err)\nprint(err)"
    assert _names(nn, src) == [(0, 5, "err")]
    assert _names(nn, "with open('f') as fh:\n    fh.read()\nfh.close()") == []


def test_loop_targets_and_names_an_earlier_iteration_bound_are_bound(nn):
    assert _names(nn, "for i in range(3):\n    if i:\n        print(prev)\n    prev = i\nprint(i, prev)") == []
    assert _names(nn, "while cond:\n    pass") == [(0, 1, "cond")]


def test_branches_are_read_generously(nn):
    assert _names(nn, "if True:\n    a = 1\nelse:\n    pass\nprint(a)") == []
    assert _names(nn, "try:\n    b = 1\nexcept Exception:\n    b = 2\nprint(b)") == []


def test_a_try_that_catches_name_error_is_not_checked_inside(nn):
    assert _names(nn, "try:\n    maybe\nexcept NameError:\n    maybe = 1\nprint(maybe)") == []
    assert _names(nn, "try:\n    maybe\nexcept KeyError:\n    pass") == [(0, 2, "maybe")]


def test_a_class_body_sees_its_own_names_but_its_methods_and_comprehensions_do_not(nn):
    assert _names(nn, "class A:\n    x = 1\n    y = x + 1") == []
    assert _names(nn, "class A:\n    x = 1\n    def f(self):\n        return x") == [(0, 4, "x")]
    assert _names(nn, "class A:\n    n = 2\n    ys = [n for _ in range(2)]") == [(0, 3, "n")]


def test_after_a_star_import_unknown_names_are_not_reported(nn):
    assert _names(nn, "print(join)", "from os.path import *", "print(join, anything)") == [(0, 1, "join")]


def test_a_match_statement_binds_its_capture_names(nn):
    assert _names(nn, "match 3:\n    case [first, *rest]:\n        print(first, rest)\n    case {'k': v, **kw}:\n"
                      "        print(v, kw)\n    case other:\n        print(other)") == []


# --------------------------------------------------------------------------- IPython syntax
def test_magics_shell_and_help_lines_are_read_as_the_kernel_reads_them(nn):
    pytest.importorskip("IPython")
    assert _names(nn, "%matplotlib inline\nx = 1", "!echo hi\nfiles = !ls\nprint(files, x)", "len?") == []
    assert _names(nn, "%time y = missing_one") == []          # a magic's argument is a string to the kernel


def test_a_cell_magic_is_skipped_unless_its_body_is_python(nn):
    assert _names(nn, "%%bash\necho $UNDEFINED") == []
    assert _names(nn, "%%time\nz = undefined_z") == [(0, 2, "undefined_z")]


def test_a_cell_that_does_not_parse_is_one_problem(nn):
    assert _names(nn, "def broken(:\n    pass") == [(0, 1, "<syntax>")]
