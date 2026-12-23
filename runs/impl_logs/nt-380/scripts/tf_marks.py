"""NT-131's TF-free health tier against this branch's preflight tests, statically (nothing imported but the rule).

For every test function in the given files: whether the ``tf`` marker rule (``tests/tf_free.py``: the module's
import-time imports, the function and the helpers it names, ``tests/tf_tests.txt``) marks it, and which listed
names no longer exist. A test the rule leaves unmarked runs in the health tier, where TensorFlow is absent: it must
not reach TensorFlow at run time (a census, a key, the training model). Fixtures are followed only through the
known chain to the ``tf`` fixture (``TF_FIXTURES``: ``census_cfg`` -> ``tiny_close_only_config`` -> ``tiny_config`` ->
``tf``), which the rule follows at collection; an explicit ``@pytest.mark.tf`` counts too.

Usage: python tf_marks.py <checkout> <test file> ...
"""
import ast
import sys
from pathlib import Path

tree = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(tree))
from tests import tf_free  # noqa: E402

listed = tf_free.listed_tests()
TF_FIXTURES = {"tf", "tiny_config", "tiny_close_only_config", "census_cfg", "make_loss_model"}


def _decorated_tf(fn):
    for d in fn.decorator_list:
        text = ast.unparse(d)
        if text in ("pytest.mark.tf", "pytest.mark.usefixtures('tf')"):
            return True
    return False


for rel in sys.argv[2:]:
    path = tree / rel
    module_tf = tf_free.module_file_needs_tf(str(path))
    mod = ast.parse(path.read_text(encoding="utf-8"))
    tests = [n for n in mod.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")]
    print(f"\n{rel}: module marked tf: {module_tf}; {len(tests)} tests")
    for t in tests:
        node = f"{rel}::{t.name}"
        by_list = node in listed
        by_def = tf_free._def_needs_tf(str(path), t.name)
        fixtures = [a.arg for a in t.args.args]
        how = ("module" if module_tf else "listed" if by_list else "def" if by_def else
               "marked" if _decorated_tf(t) else "fixture" if set(fixtures) & TF_FIXTURES else "-")
        print(f"  {'tf' if how != '-' else '  '} [{how:7}] {t.name}  fixtures={fixtures}")
    stale = sorted(n for n in listed if n.startswith(rel + "::") and n.split("::")[1] not in {t.name for t in tests})
    if stale:
        print(f"  LISTED BUT MISSING: {stale}")
