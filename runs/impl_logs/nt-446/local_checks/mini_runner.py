"""A lean check of test functions without pytest and without TensorFlow (the gate was BUSY all night).

Runs every test_* function of the given files whose only fixtures are tmp_path (and simple parametrize marks);
TensorFlow is blocked, so a file or test that needs it reports an import error instead of loading it.
Usage: python mini_runner.py <worktree> <test file> ...
"""
from __future__ import annotations

import importlib.util
import inspect
import itertools
import pathlib
import sys
import tempfile
import time
import traceback

sys.modules["tensorflow"] = None          # block TF: an import raises ImportError
root = pathlib.Path(sys.argv[1])
sys.path[:0] = [str(root / "src"), str(root / "tests"), str(root)]
scratch = pathlib.Path(__file__).parent / "mini_tmp"
scratch.mkdir(exist_ok=True)
counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}


def _cases(fn):
    marks = [m for m in getattr(fn, "pytestmark", []) if m.name == "parametrize"]
    if not marks:
        return [{}]
    grids = []
    for m in marks:
        names = [s.strip() for s in (m.args[0].split(",") if isinstance(m.args[0], str) else m.args[0])]
        vals = []
        for v in m.args[1]:
            v = getattr(v, "values", v)               # pytest.param
            vals.append(dict(zip(names, v if len(names) > 1 else (v,))))
        grids.append(vals)
    return [dict(kv for d in combo for kv in d.items()) for combo in itertools.product(*grids)]


for f in sys.argv[2:]:
    spec = importlib.util.spec_from_file_location(pathlib.Path(f).stem, root / f)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except BaseException as e:                       # noqa: BLE001
        print(f"IMPORT-ERROR {f}: {type(e).__name__}: {e}", flush=True)
        continue
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if not name.startswith("test_") or fn.__module__ != mod.__name__:
            continue
        marks = {m.name for m in getattr(fn, "pytestmark", [])}
        if marks & {"slow", "gpu", "tf"}:
            print(f"SKIP {f}::{name} (marked {sorted(marks & {'slow', 'gpu', 'tf'})})", flush=True)
            counts["SKIP"] += 1
            continue
        for case in _cases(fn):
            params = [p for p in inspect.signature(fn).parameters if p not in case]
            if any(p != "tmp_path" for p in params):
                print(f"SKIP {f}::{name} (fixtures {params})", flush=True)
                counts["SKIP"] += 1
                break
            kw = dict(case)
            if "tmp_path" in params:
                kw["tmp_path"] = pathlib.Path(tempfile.mkdtemp(dir=scratch))
            t0 = time.time()
            try:
                fn(**kw)
                print(f"PASS {f}::{name}{case or ''} {time.time() - t0:.1f}s", flush=True)
                counts["PASS"] += 1
            except BaseException as e:               # noqa: BLE001
                if type(e).__name__ == "Skipped":
                    print(f"SKIP {f}::{name} ({e})", flush=True)
                    counts["SKIP"] += 1
                    continue
                print(f"FAIL {f}::{name}{case or ''}", flush=True)
                traceback.print_exc()
                counts["FAIL"] += 1
print(f"TOTAL {counts}; tensorflow loaded: {sys.modules.get('tensorflow') is not None}", flush=True)
