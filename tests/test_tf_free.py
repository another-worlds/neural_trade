"""NT-131: the TF-free health tier - the ``tf`` marker's rule (tests/tf_free.py) and the imports that must stay light.

Run where TensorFlow is absent (the CI job ``health``) or blocked (``NT_BLOCK_TF=1``), these tests are part of the
tier itself; the subprocess checks block TensorFlow on their own, so they hold on the full suite too.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests import tf_free

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"

_BLOCK = "import sys\nfor _n in ('tensorflow', 'keras', 'tensorboard'):\n    sys.modules[_n] = None\n"


def _python(code: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=str(SRC), CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, timeout=300, cwd=str(REPO))


def _library_modules():
    for f in sorted((SRC / "neural_trade").rglob("*.py")):
        rel = f.relative_to(SRC).with_suffix("")
        parts = rel.parts[:-1] if rel.name == "__init__" else rel.parts
        yield ".".join(parts)


@pytest.mark.parametrize("module, name", [
    ("neural_trade", None),
    ("neural_trade.telemetry.epoch_logger", "read_metrics"),
    ("neural_trade.evaluation.report", "evaluate"),
    ("neural_trade.evaluation", "EvalReport"),
    ("neural_trade.strategy", "backtest"),
    ("neural_trade.calibration.pipeline", "CalibrationPipeline"),
    ("neural_trade.experiments.scorer", "fit_and_backtest"),
])
def test_these_imports_leave_tensorflow_out(module, name):
    """Without TensorFlow (made unimportable) the import works, and with it installed nothing imports it."""
    what = f"from {module} import {name}" if name else f"import {module}"
    blocked = _python(_BLOCK + what + "\nprint('ok')")
    assert blocked.returncode == 0 and blocked.stdout.strip().endswith("ok"), blocked.stderr[-3000:]
    free = _python(f"import sys\n{what}\nprint('tensorflow' in sys.modules, 'keras' in sys.modules)")
    assert free.returncode == 0, free.stderr[-3000:]
    assert free.stdout.split()[-2:] == ["False", "False"], f"{what} imported TensorFlow"


def test_every_library_module_the_rule_calls_light_imports_without_tensorflow():
    """The static rule against reality, for the package: each module the rule says imports no TensorFlow is imported
    with TensorFlow blocked; one that reaches it anyway is a hole in the rule (a test importing it would be untagged).
    Failures for other missing packages (the desk's extras) are not this test's business."""
    light = [m for m in _library_modules() if not tf_free.module_needs_tf(m)]
    assert len(light) > 100
    code = _BLOCK + textwrap.dedent(f"""
        import importlib, json
        sys.path.insert(0, {str(REPO)!r})
        from tests.tf_free import is_blocked_error
        bad = []
        for m in {light!r}:
            try:
                importlib.import_module(m)
            except BaseException as exc:
                if is_blocked_error(exc):
                    bad.append(m)
        print(json.dumps(bad))
    """)
    proc = _python(code)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert proc.stdout.strip().splitlines()[-1] == "[]", f"reach TensorFlow though the rule says not: {proc.stdout}"


def test_the_rule_on_known_modules():
    assert tf_free.module_needs_tf("neural_trade.training.trainer")
    assert tf_free.module_needs_tf("neural_trade.telemetry.epoch_callback")
    assert tf_free.module_needs_tf("tensorflow.keras")
    for light in ("neural_trade", "neural_trade.telemetry.epoch_logger", "neural_trade.evaluation.report",
                  "neural_trade.strategy", "neural_trade.core.config"):
        assert not tf_free.module_needs_tf(light), light


def _rule_on(tmp_path, text: str) -> bool:
    f = tmp_path / "test_probe.py"
    f.write_text(textwrap.dedent(text), encoding="utf-8")
    return tf_free.module_file_needs_tf(str(f))


@pytest.mark.parametrize("text, needs", [
    ("import numpy\n", False),
    ("import tensorflow as tf\n", True),
    ("from neural_trade.training.trainer import train_and_evaluate\n", True),
    ("from neural_trade.training import trainer\n", True),                       # a submodule by `from pkg import`
    ("from neural_trade.evaluation import applied_period_stats\n", True),        # a lazy name (_LAZY map)
    ("from neural_trade.evaluation import EvalReport\n", False),
    ("from neural_trade.telemetry.epoch_logger import JsonlEpochLogger\n", True),  # the old path of the callback
    ("def test_x():\n    import tensorflow\n", False),                          # function bodies run later
    ("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import tensorflow\n", False),
    ("try:\n    import keras\nexcept ImportError:\n    keras = None\n", True),
    ("import pytest\npytestmark = pytest.mark.tf\n", True),                     # the explicit module tag
    ("import pytest\npytestmark = [pytest.mark.slow, pytest.mark.usefixtures('tf')]\n", True),
    ("import pytest\npytestmark = pytest.mark.slow\n", False),
    ("import pytest\nTF = pytest.importorskip('tensorflow')\n", True),
])
def test_the_rule_on_module_text(tmp_path, text, needs):
    assert _rule_on(tmp_path, text) is needs


def test_the_rule_follows_a_test_into_its_helpers(tmp_path):
    """Per test: the imports in its body and in the module-level helpers it names, transitively."""
    f = tmp_path / "test_probe.py"
    f.write_text(textwrap.dedent("""
        def _deep():
            from neural_trade.training.trainer import train_and_evaluate
            return train_and_evaluate

        def _helper():
            return _deep()

        def _light():
            import numpy
            return numpy

        def test_direct():
            import tensorflow

        def test_via_helpers():
            _helper()

        def test_light():
            _light()
    """), encoding="utf-8")
    assert tf_free._def_needs_tf(str(f), "test_direct")
    assert tf_free._def_needs_tf(str(f), "test_via_helpers")
    assert not tf_free._def_needs_tf(str(f), "test_light")


def test_items_are_marked_by_the_rule(request):
    """This module's own items: none needs TensorFlow, so none carries the marker (the rule ran in conftest)."""
    assert request.node.get_closest_marker("tf") is None


@pytest.mark.skipif(importlib.util.find_spec("tensorflow") is not None, reason="TensorFlow is installed and not blocked")
def test_tensorflow_is_really_absent_in_this_tier():
    with pytest.raises(ImportError):
        import tensorflow  # noqa: F401


def test_every_listed_test_exists():
    """tests/tf_tests.txt names only tests that exist: a renamed or deleted test fails here, so the list cannot rot."""
    import ast

    listed = tf_free.listed_tests()
    assert len(listed) > 0
    stale = []
    for nodeid in sorted(listed):
        rel, *names = nodeid.split("::")
        path = tf_free.REPO_ROOT / rel
        if not path.exists():
            stale.append(nodeid)
            continue
        defs = {n.name for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        if not set(names) <= defs:
            stale.append(nodeid)
    assert stale == [], f"tests/tf_tests.txt names tests that do not exist: {stale}"


def test_a_listed_test_is_marked_and_its_parameters_too():
    class Item:
        def __init__(self, nodeid):
            self.nodeid = nodeid
            self.path = tf_free.REPO_ROOT / nodeid.split("::")[0]
            self.fixturenames = ()

    listed = sorted(tf_free.listed_tests())[0]
    assert tf_free._item_node_id(Item(listed + "[a-b]")) == listed
    assert tf_free.item_needs_tf(Item(listed + "[a-b]"))
    assert tf_free.base_node_id("tests\\x.py::T::test_a[1 2]") == "tests/x.py::T::test_a"


def test_the_list_is_refreshed_from_a_blocked_log(tmp_path):
    log = textwrap.dedent("""\
        ________________ test_lazy[p1] ________________
        E   ModuleNotFoundError: import of tensorflow halted; None in sys.modules
        _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
        _ ERROR at setup of test_fixture_lazy _
        E   ModuleNotFoundError: No module named 'tensorflow'
        ________________ test_timeout ________________
        E   subprocess.TimeoutExpired: timed out after 30 seconds
        =========================== short test summary info ============================
        FAILED tests/test_a.py::test_lazy[p1]
        FAILED tests/test_a.py::test_lazy[p2] - ModuleNotFoundError: import of tensorflow halted; None in sys.modules
        ERROR tests/test_a.py::test_fixture_lazy
        FAILED tests/test_a.py::test_timeout
        """)
    assert tf_free.failing_ids_with_tf_evidence(log) == ["tests/test_a.py::test_lazy", "tests/test_a.py::test_fixture_lazy"]
    f = tmp_path / "log.txt"
    f.write_text(log, encoding="utf-8")
    manifest = tmp_path / "tf_tests.txt"
    manifest.write_text("# header\ntests/test_a.py::test_fixture_lazy\n", encoding="utf-8")
    assert tf_free.add_from_log(str(f), manifest) == ["tests/test_a.py::test_lazy"]
    assert tf_free.add_from_log(str(f), manifest) == []
    assert manifest.read_text(encoding="utf-8").splitlines() == [
        "# header", "tests/test_a.py::test_fixture_lazy", "tests/test_a.py::test_lazy"]
