"""mini_runner with fixtures: the test module's and tests/conftest.py's fixtures resolved recursively (cached per
module run; teardown ignored), plus tmp_path and monkeypatch. TensorFlow blocked. Only the named tests run.
Usage: python mini_runner2.py <worktree> <file>::<test> ...
"""
from __future__ import annotations

import importlib.util
import inspect
import pathlib
import sys
import tempfile
import time
import traceback

sys.modules["tensorflow"] = None
root = pathlib.Path(sys.argv[1])
sys.path[:0] = [str(root / "src"), str(root / "tests"), str(root)]
scratch = pathlib.Path(__file__).parent / "mini_tmp"
scratch.mkdir(exist_ok=True)

from _pytest.monkeypatch import MonkeyPatch  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fixtures(mod):
    out = {}
    for name, obj in vars(mod).items():
        if type(obj).__name__ == "FixtureFunctionDefinition":
            out[getattr(obj, "name", name) or name] = obj._get_wrapped_function()
    return out


conftest = _load(root / "tests" / "conftest.py", "tests.conftest")
base_fx = _fixtures(conftest)
mods, results = {}, []
for target in sys.argv[2:]:
    f, test = target.split("::")
    if f not in mods:
        mods[f] = (_load(root / f, "tests." + pathlib.Path(f).stem), {})
    mod, cache = mods[f]
    fx = dict(base_fx, **_fixtures(mod))
    mp = MonkeyPatch()

    def get(name, mp=mp, fx=fx, cache=cache):
        if name == "tmp_path":
            return pathlib.Path(tempfile.mkdtemp(dir=scratch))
        if name == "monkeypatch":
            return mp
        if name in cache:
            return cache[name]
        fn = fx[name]
        val = fn(**{p: get(p) for p in inspect.signature(fn).parameters})
        if inspect.isgenerator(val):
            val = next(val)
        cache[name] = val
        return val

    fn = getattr(mod, test)
    t0 = time.time()
    try:
        fn(**{p: get(p) for p in inspect.signature(fn).parameters})
        print(f"PASS {target} {time.time() - t0:.1f}s", flush=True)
        results.append("PASS")
    except BaseException:                            # noqa: BLE001
        print(f"FAIL {target}", flush=True)
        traceback.print_exc()
        results.append("FAIL")
    finally:
        mp.undo()
print(f"TOTAL pass {results.count('PASS')} fail {results.count('FAIL')}; "
      f"tensorflow loaded: {sys.modules.get('tensorflow') is not None}", flush=True)
