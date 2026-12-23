"""Which tests need TensorFlow: the rule behind the ``tf`` marker, and the TF-free health tier (NT-131).

The tier ``pytest -m "not gpu and not slow and not tf"`` must run where TensorFlow is not installed (the CI job
``health``). Two parts keep the ``tf`` marker honest:

1. **A static rule** (:func:`item_needs_tf`), applied by ``tests/conftest.py`` to every collected test. A test needs
   TensorFlow when any of these reaches ``tensorflow`` or ``keras``:

   - the imports its module runs at import time (module body and class bodies, not function bodies);
   - the imports inside the test function, and inside the module-level helpers it names (transitively);
   - the imports inside every fixture in its closure (the ``tf`` fixture's ``pytest.importorskip("tensorflow")``
     included);
   - an explicit module tag, ``pytestmark = pytest.mark.tf`` (or ``usefixtures("tf")``): needed when the module's
     import itself reaches TensorFlow through a call (a parametrize list built by library code), because without
     TensorFlow such a module must not even be collected.

   "Reaches" follows each imported module of the repository (``neural_trade.*``, ``tests.*``, ``scripts.*``) through
   the imports *it* runs at import time, transitively; a lazy import inside one of its functions does not count,
   because importing the module does not run it.

   - a listed test: ``tests/tf_tests.txt`` names, one node id per line (without a parameter bracket), the tests
     that reach TensorFlow only at run time, through a library function that imports it lazily (training, the
     preflight's census, the engine's runner). An import graph cannot see those calls; the list is refreshed from a
     blocked run's log with ``python tests/tf_free.py add-from-log <log>`` (see part 2).

2. **A check that fails when the rule is wrong.** With ``NT_BLOCK_TF=1`` (or TensorFlow absent),
   :func:`block_tensorflow` puts ``None`` into ``sys.modules`` for the blocked names, which is how Python spells "not
   installed": ``import tensorflow`` raises ``ModuleNotFoundError`` and ``importlib.util.find_spec`` returns None. A
   test that the rule left untagged but that reaches TensorFlow at run time (through a helper the rule cannot see,
   ``importlib.import_module`` with a computed name, a subprocess) then fails, and ``conftest.py`` adds a line naming
   the cause. The CI job ``health`` runs the tier on an environment without TensorFlow; locally,
   ``NT_BLOCK_TF=1`` emulates it in-process (a subprocess a test starts is not blocked locally).

Nothing here imports TensorFlow.
"""
from __future__ import annotations

import ast
import functools
import inspect
import os
import re
import sys
import textwrap
from pathlib import Path
from typing import Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"

# Top-level names whose import means "needs TensorFlow". keras 2.10 and tensorboard come only with tensorflow.
BLOCKED = ("tensorflow", "keras", "tensorboard", "tensorflow_estimator", "tensorflow_probability")
BLOCK_ENV = "NT_BLOCK_TF"
BLOCKED_HINT = ("NT-131: this test reached TensorFlow but carries no `tf` marker, so the TF-free health tier ran it. "
                "Mark it `@pytest.mark.tf` (or `pytestmark = pytest.mark.tf`), or remove the TensorFlow dependency; "
                "tests/tf_free.py describes the rule that missed it.")


def is_blocked_name(name: str) -> bool:
    return name.split(".", 1)[0] in BLOCKED


def block_tensorflow() -> None:
    """Make every blocked module look uninstalled in this process (``None`` in ``sys.modules``)."""
    for name in BLOCKED:
        if sys.modules.get(name) is not None:
            raise RuntimeError(f"{name} is already imported; {BLOCK_ENV}=1 must take effect before it")
        sys.modules[name] = None  # type: ignore[assignment]


def block_requested() -> bool:
    return os.environ.get(BLOCK_ENV, "") not in ("", "0")


def is_blocked_error(exc: BaseException) -> bool:
    """True when ``exc`` (or its cause chain) says a blocked module is missing."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ImportError):
            name = getattr(exc, "name", None) or ""
            if is_blocked_name(name) or any(f"'{b}" in str(exc) or f"of {b}" in str(exc) for b in BLOCKED):
                return True
        exc = exc.__cause__ or exc.__context__
    return False


# --------------------------------------------------------------------------- resolving repository modules

def _module_file(name: str) -> Optional[Path]:
    """The file of a repository module (``neural_trade.*``, ``tests.*``, ``scripts.*``), or None."""
    parts = name.split(".")
    root = SRC_ROOT if parts[0] == "neural_trade" else REPO_ROOT if parts[0] in ("tests", "scripts") else None
    if root is None:
        return None
    base = root.joinpath(*parts)
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def _is_package(name: str) -> bool:
    f = _module_file(name)
    return f is not None and f.name == "__init__.py"


def _absolute(module: Optional[str], level: int, importer: str) -> Optional[str]:
    if level == 0:
        return module
    pkg = importer if _is_package(importer) else importer.rpartition(".")[0]
    for _ in range(level - 1):
        pkg = pkg.rpartition(".")[0]
    return f"{pkg}.{module}" if module else pkg


def _targets(node: ast.AST, importer: str) -> list[str]:
    """Module names an import statement loads (parents included, as Python does)."""
    names: list[str] = []
    if isinstance(node, ast.Import):
        names = [a.name for a in node.names]
    elif isinstance(node, ast.ImportFrom):
        base = _absolute(node.module, node.level, importer)
        if base is None:
            return []
        names = [base]
        # `from pkg import sub` loads pkg.sub when sub is a submodule, and a name of the module's `_LAZY` map loads
        # the module the map names (a PEP 562 `__getattr__`, as in neural_trade.evaluation)
        for a in node.names:
            if a.name == "*":
                continue
            if _module_file(f"{base}.{a.name}"):
                names.append(f"{base}.{a.name}")
            elif a.name in _lazy_map(base):
                names.append(_lazy_map(base)[a.name])
    out = []
    for n in names:
        parts = n.split(".")
        out += [".".join(parts[: i + 1]) for i in range(len(parts))]
    return out


@functools.lru_cache(maxsize=None)
def _lazy_map(name: str) -> dict:
    """A repository module's module-level ``_LAZY = {"attr": "module", ...}`` literal (its lazy names), or {}."""
    f = _module_file(name)
    tree = _parse(str(f)) if f is not None else None
    for s in (tree.body if tree is not None else []):
        if isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_LAZY" for t in s.targets):
            try:
                value = ast.literal_eval(s.value)
            except ValueError:
                return {}
            return value if isinstance(value, dict) else {}
    return {}


def _string_imports(node: ast.AST) -> list[str]:
    """``pytest.importorskip("x")`` / ``importlib.import_module("x")`` / ``__import__("x")`` with a literal name."""
    if not isinstance(node, ast.Call) or not node.args:
        return []
    f = node.func
    fname = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
    arg = node.args[0]
    if fname in ("importorskip", "import_module", "__import__") and isinstance(arg, ast.Constant) \
            and isinstance(arg.value, str):
        return [arg.value]
    return []


def _is_type_checking(test: ast.AST) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or \
        (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


def _import_time_imports(tree: ast.AST, importer: str) -> list[str]:
    """Imports that run when the module is imported: the module body and class bodies, not function bodies."""
    out: list[str] = []

    def scan(node):
        for n in ast.walk(node):
            out.extend(_string_imports(n))

    def visit(stmts):
        for s in stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d in s.decorator_list + s.args.defaults + [d for d in s.args.kw_defaults if d is not None]:
                    scan(d)  # decorators and defaults run at import time; the body does not
                continue
            if isinstance(s, (ast.Import, ast.ImportFrom)):
                out.extend(_targets(s, importer))
                continue
            if isinstance(s, ast.If) and _is_type_checking(s.test):
                visit(s.orelse)
                continue
            blocks = [getattr(s, f) for f in ("body", "orelse", "finalbody") if isinstance(getattr(s, f, None), list)]
            blocks += [h.body for h in getattr(s, "handlers", [])]
            for child in ast.iter_child_nodes(s):
                if isinstance(child, (ast.expr, ast.withitem, ast.keyword)):
                    scan(child)
            for b in blocks:
                visit(b)

    visit(tree.body)
    return out


@functools.lru_cache(maxsize=None)
def _parse(path: str) -> Optional[ast.Module]:
    try:
        return ast.parse(Path(path).read_text(encoding="utf-8", errors="ignore"))
    except (OSError, SyntaxError):
        return None


@functools.lru_cache(maxsize=None)
def _edges(name: str) -> tuple:
    """The modules that importing ``name`` imports directly (only repository modules have a file to read)."""
    f = _module_file(name)
    tree = _parse(str(f)) if f is not None else None
    if tree is None:
        return ()
    return tuple(t for t in _import_time_imports(tree, name) if t != name)


@functools.lru_cache(maxsize=None)
def module_needs_tf(name: str) -> bool:
    """Whether importing the module ``name`` imports a blocked module (statically, transitively)."""
    parts = name.split(".")
    seen, todo = set(), [".".join(parts[: i + 1]) for i in range(len(parts))]   # importing a.b.c runs a and a.b first
    while todo:
        n = todo.pop()
        if is_blocked_name(n):
            return True
        if n in seen:
            continue
        seen.add(n)
        todo.extend(_edges(n))  # third-party and stdlib modules have no edges: none of them imports TensorFlow
    return False


def imports_need_tf(names: Iterable[str]) -> bool:
    return any(module_needs_tf(n) for n in names)


# --------------------------------------------------------------------------- tests and fixtures

def _module_name_of(path: Path) -> str:
    rel = path.resolve().relative_to(REPO_ROOT)
    return ".".join(rel.with_suffix("").parts)


@functools.lru_cache(maxsize=None)
def module_file_needs_tf(path: str) -> bool:
    """Whether importing the test module ``path`` imports TensorFlow (its import-time imports, transitively)."""
    p = Path(path)
    tree = _parse(str(p))
    if tree is None:
        return False
    if _declares_tf(tree):
        return True
    try:
        importer = _module_name_of(p)
    except ValueError:
        importer = p.stem
    return imports_need_tf(_import_time_imports(tree, importer))


def _declares_tf(tree: ast.Module) -> bool:
    """A module-level ``pytestmark`` naming ``pytest.mark.tf`` or ``usefixtures("tf")``: the explicit tag for a
    module whose import reaches TensorFlow through a call the rule cannot follow (its collection then needs it)."""
    for s in tree.body:
        targets = s.targets if isinstance(s, ast.Assign) else [s.target] if isinstance(s, ast.AnnAssign) else []
        if not any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets) or s.value is None:
            continue
        for n in ast.walk(s.value):
            if isinstance(n, ast.Attribute) and n.attr == "tf" and isinstance(n.value, ast.Attribute) \
                    and n.value.attr == "mark":
                return True
            if isinstance(n, ast.Constant) and n.value == "tf":
                return True
    return False


def _all_imports(node: ast.AST, importer: str) -> list[str]:
    out: list[str] = []
    for n in ast.walk(node):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            out.extend(_targets(n, importer))
        else:
            out.extend(_string_imports(n))
    return out


@functools.lru_cache(maxsize=None)
def _module_helpers(path: str) -> dict:
    """Module-level function and class definitions of a file, by name."""
    tree = _parse(path)
    if tree is None:
        return {}
    return {s.name: s for s in tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


@functools.lru_cache(maxsize=None)
def _def_needs_tf(path: str, name: str) -> bool:
    """Whether the module-level def ``name`` in ``path`` (and the helpers it names there) imports TensorFlow."""
    helpers = _module_helpers(path)
    try:
        importer = _module_name_of(Path(path))
    except ValueError:
        importer = Path(path).stem
    seen, todo = set(), [name]
    while todo:
        n = todo.pop()
        if n in seen or n not in helpers:
            continue
        seen.add(n)
        node = helpers[n]
        if imports_need_tf(_all_imports(node, importer)):
            return True
        todo += [x.id for x in ast.walk(node) if isinstance(x, ast.Name) and x.id in helpers]
    return False


@functools.lru_cache(maxsize=None)
def _function_needs_tf(func) -> bool:
    """Whether a test or fixture function (and the module-level helpers it names) imports TensorFlow.

    Functions outside the repository (pytest's own fixtures, plugins) are taken as TensorFlow-free."""
    func = inspect.unwrap(func)
    try:
        path = inspect.getsourcefile(func)
    except TypeError:
        return False
    if not path or REPO_ROOT not in Path(path).resolve().parents:
        return False
    qual = getattr(func, "__qualname__", "")
    top = qual.split(".")[0]
    if top in _module_helpers(path):
        if "." not in qual or "<locals>" in qual:
            return _def_needs_tf(path, top)
    # a method of a test class, or a def the module table does not hold: parse its own source
    try:
        src = textwrap.dedent(inspect.getsource(func))
        node = ast.parse(src)
    except (OSError, TypeError, SyntaxError):
        return False
    try:
        importer = _module_name_of(Path(path))
    except ValueError:
        importer = Path(path).stem
    if imports_need_tf(_all_imports(node, importer)):
        return True
    helpers = _module_helpers(path)
    return any(_def_needs_tf(path, x.id) for x in ast.walk(node) if isinstance(x, ast.Name) and x.id in helpers)


MANIFEST = REPO_ROOT / "tests" / "tf_tests.txt"


def base_node_id(nodeid: str) -> str:
    """``tests/x.py::test_a[p1]`` -> ``tests/x.py::test_a``; backslashes become slashes."""
    nodeid = nodeid.strip().replace("\\", "/")
    return nodeid.split("[", 1)[0]


@functools.lru_cache(maxsize=None)
def listed_tests(path: str = str(MANIFEST)) -> frozenset:
    """The node ids of ``tests/tf_tests.txt`` (comments and blank lines skipped)."""
    p = Path(path)
    if not p.exists():
        return frozenset()
    out = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(base_node_id(line))
    return frozenset(out)


def _item_node_id(item) -> str:
    path = Path(str(getattr(item, "path", None) or item.fspath)).resolve()
    try:
        rel = path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = path.as_posix()
    parts = item.nodeid.replace("\\", "/").split("::")[1:]
    return base_node_id("::".join([rel] + parts))


def item_needs_tf(item) -> bool:
    """The static rule for one collected pytest item (see the module docstring)."""
    if "tf" in getattr(item, "fixturenames", ()):
        return True
    if _item_node_id(item) in listed_tests():
        return True
    path = str(getattr(item, "path", None) or item.fspath)
    if module_file_needs_tf(path):
        return True
    func = getattr(item, "function", None)
    if func is not None and _function_needs_tf(func):
        return True
    info = getattr(item, "_fixtureinfo", None)
    for defs in (getattr(info, "name2fixturedefs", None) or {}).values():
        for d in defs:
            f = getattr(d, "func", None)
            if f is not None and _function_needs_tf(f):
                return True
    return False


# --------------------------------------------------------------------------- refreshing the list

_SUMMARY = ("FAILED ", "ERROR ")
_EVIDENCE = ("None in sys.modules", "NT-131 tf marker", "No module named 'tensorflow'", "No module named 'keras'")


def failing_ids_with_tf_evidence(log_text: str) -> list:
    """Base node ids from a pytest log's short summary whose failure shows a blocked TensorFlow import.

    Run the tier with ``-rfE`` (the default ``-q`` summary) so every failure has a summary line; a summary line with a
    blocked-import message (``-rfE`` prints the message after `` - ``), or a failure section that shows one, counts."""
    lines = log_text.splitlines()
    ids = []
    for line in lines:
        if line.startswith(_SUMMARY):
            rest = line.split(" ", 1)[1]
            nodeid, _, msg = rest.partition(" - ")
            ids.append((base_node_id(nodeid), msg))
    # failure sections: the text between headers "____ name ____"
    hdr = re.compile(r"^_+ (?:ERROR at (?:setup|teardown) of )?([A-Za-z][^\s\[]*(?:\[.*\])?) _+$")
    evidence = set()
    cur = None
    for line in lines:
        m = hdr.match(line)
        if m:
            cur = m.group(1).split("[", 1)[0].split(".")[-1]
            continue
        if line.startswith("=") and "short test summary" in line:
            cur = None
        if cur and any(e in line for e in _EVIDENCE):
            evidence.add(cur)
    out = []
    for nodeid, msg in ids:
        name = nodeid.split("::")[-1]
        if any(e in msg for e in _EVIDENCE) or name in evidence:
            if nodeid not in out:
                out.append(nodeid)
    return out


def add_from_log(log_path: str, manifest: Path = MANIFEST) -> list:
    """Add the log's failing ids that show a blocked TensorFlow import to ``tests/tf_tests.txt``; return the new ones."""
    found = failing_ids_with_tf_evidence(Path(log_path).read_text(encoding="utf-8", errors="replace"))
    have = set(listed_tests(str(manifest)))
    new = [x for x in found if x not in have]
    if new:
        text = manifest.read_text(encoding="utf-8") if manifest.exists() else ""
        if text and not text.endswith("\n"):
            text += "\n"
        manifest.write_text(text + "".join(x + "\n" for x in sorted(new)), encoding="utf-8")
        listed_tests.cache_clear()
    return new


if __name__ == "__main__":  # python tests/tf_free.py add-from-log <log>
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add-from-log", help="add the blocked-TF failures of a tier log to tests/tf_tests.txt")
    a.add_argument("log")
    args = ap.parse_args()
    added = add_from_log(args.log)
    sys.stdout.write(f"added {len(added)} test ids to {MANIFEST.relative_to(REPO_ROOT).as_posix()}\n")
    for x in added:
        sys.stdout.write(f"  {x}\n")
