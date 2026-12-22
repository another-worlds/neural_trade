"""A pytest plugin for a numpy-only run (NT-127): TensorFlow is never loaded.

It blocks every import of tensorflow / keras, so a test that needs TensorFlow fails at once instead of loading it, and
it stubs the two evaluation submodules that import TensorFlow at module level only to be re-exported by the
package's __init__ (applied_periods, permutation_importance): a call into a stub raises. Prints the process's peak
working set at the end.

    PYTHONPATH=<worktree>/src;<this folder> python -m pytest -p no_tf_plugin <test files>
"""
import importlib.abc
import importlib.machinery
import sys
import types


class _Refuse(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise ImportError(f"blocked in this numpy-only run: {module.__name__}")


class _BlockTF(importlib.abc.MetaPathFinder):
    """find_spec answers (TensorFlow is installed: importlib.util.find_spec stays truthful); an import fails."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("tensorflow", "keras", "tensorboard"):
            return importlib.machinery.ModuleSpec(name, _Refuse())
        return None


sys.meta_path.insert(0, _BlockTF())


def _stub(name, *attrs):
    mod = types.ModuleType(name)

    def _missing(*_a, **_k):
        raise RuntimeError(f"{name} is stubbed in this numpy-only run")

    for attr in attrs:
        setattr(mod, attr, _missing)
    sys.modules[name] = mod


_stub("neural_trade.evaluation.applied_periods", "applied_period_samples", "applied_period_stats",
      "write_applied_period_report")
_stub("neural_trade.evaluation.permutation_importance", "GroupImportance", "grouped_importance",
      "importance_from_model", "indicator_channel_groups")


def pytest_sessionfinish(session, exitstatus):
    try:
        import psutil

        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", mi.rss)
        print(f"\n[no_tf_plugin] tensorflow loaded: {'tensorflow' in sys.modules}; peak working set "
              f"{peak / 2 ** 20:.0f} MB")
    except Exception as exc:  # noqa: BLE001
        print(f"\n[no_tf_plugin] memory not read: {exc}")
