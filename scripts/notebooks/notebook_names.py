"""Names a notebook uses before it binds them (NT-343): a NameError found by reading, not by executing.

    from notebook_names import undefined_names, code_cells
    problems = undefined_names(code_cells(nb))     # nb: a parsed .ipynb (dict) or a nbformat notebook

``check.py`` runs it on the saved notebooks and ``tests/test_notebook_names.py`` on what ``build.py`` generates,
so a cell that calls a function no earlier cell imported fails before anybody executes the notebook (NT-309's
notebook 04 cell called ``attach_reference_context`` without its import, and no test executes 04).

How a name is judged, following Python's own scoping:

- **Module level runs in cell order.** A name read by code that runs when its cell runs (statements, decorators,
  default arguments, annotations, class bodies, comprehensions) must be bound earlier: in an earlier cell, or
  earlier in the same cell. ``del`` unbinds it again.
- **A function or lambda body runs when it is called**, so for its free names a binding anywhere in the notebook at
  module level is enough (or in an enclosing function, or a ``global`` declaration that some function assigns).
  Its own locals (parameters, assignments, imports, loop and ``with`` targets, walrus) are local wherever they are
  bound in the body.
- **Branches are read generously**, so the check raises no false alarms on correct code: after an ``if``, ``try``
  or loop, a name bound in any branch counts as bound, and a loop body sees what the body binds anywhere (an
  earlier iteration may have bound it). A ``try`` whose handler catches ``NameError`` is not checked inside.
- **Comprehensions** bind their targets in their own scope; the first iterable is read in the enclosing scope; a
  walrus inside binds in the enclosing scope. ``except ... as e`` binds ``e`` in its handler only.
- **Class bodies** see their own names in order; functions defined in a class do not see them.
- **Star imports** (``from m import *``) bind names nobody can list without importing ``m``: once one has run,
  a name not otherwise known is not reported.
- **IPython syntax** (``%magic``, ``%%cell magic``, ``!shell``, ``name?``) is translated by IPython's own input
  transformer, as the kernel does; a cell magic whose body is not Python (``%%bash``, ``%%html`` ...) is skipped.

Builtins come from :mod:`builtins`; the names the IPython kernel adds are :data:`KERNEL_NAMES`, an explicit list.
A cell that does not parse is reported as one problem with the name ``<syntax>``.
"""
from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass
from typing import Iterable, List, Optional, Set, Tuple

# The names the IPython kernel puts into a notebook's namespace (beyond the builtins), one per entry.
KERNEL_NAMES = frozenset({
    "display",       # IPython.display.display, injected into the kernel's builtins
    "get_ipython",   # the running shell; IPython's transformer turns every magic into a call on it
    "In",            # the list of executed cell sources
    "Out",           # the dict of cell results by execution count
    "_",             # the last result
    "__",            # the result before it
    "___",           # the result before that
    "_i",            # the last input
    "_ii",           # the input before it
    "_iii",          # the input before that
    "_ih",           # alias of In
    "_oh",           # alias of Out
    "_dh",           # the list of working directories
    "exit",          # IPython's own exit (not site's, which a kernel may not have)
    "quit",          # likewise
})

BUILTIN_NAMES = frozenset(dir(builtins))

# Cell magics whose body is Python (the body is checked); any other cell magic's body is skipped.
PYTHON_CELL_MAGICS = frozenset({"time", "timeit", "capture", "prun", "debug"})

_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


@dataclass(frozen=True)
class Unbound:
    cell: object     # the cell's key as given (check.py: its index in the notebook's cells)
    line: int        # 1-based line in the cell's source
    name: str        # "<syntax>" for a cell that does not parse

    def __str__(self) -> str:
        return f"cell {self.cell} line {self.line}: {self.name}"


def code_cells(nb) -> List[Tuple[int, str]]:
    """(index in ``nb['cells']``, source) of every code cell, in order."""
    out = []
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            src = cell["source"]
            out.append((i, src if isinstance(src, str) else "".join(src)))
    return out


# --------------------------------------------------------------------------- IPython syntax
def _python_source(src: str) -> Optional[str]:
    """The cell as Python, as the kernel would run it; None for a cell magic whose body is not Python."""
    lines = src.split("\n")
    first = next((ln.strip() for ln in lines if ln.strip()), "")
    if first.startswith("%%"):
        magic = first[2:].split(None, 1)[0] if len(first) > 2 else ""
        if magic not in PYTHON_CELL_MAGICS:
            return None
        k = next(i for i, ln in enumerate(lines) if ln.strip())
        lines[k] = ""                      # keep the line numbers: the body is the rest
        src = "\n".join(lines)
    try:
        ast.parse(src)
        return src                          # plain Python (no line magic can parse)
    except SyntaxError:
        pass
    try:
        from IPython.core.inputtransformer2 import TransformerManager
    except ImportError:                     # no IPython: report the cell as it is
        return src
    return TransformerManager().transform_cell(src)


# --------------------------------------------------------------------------- what a scope binds
def _target_names(node) -> Set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}


class _Bindings(ast.NodeVisitor):
    """Every name a scope binds, wherever in its body (not inside nested functions, lambdas or classes, whose own
    names stay theirs; a comprehension's targets are its own too, but a walrus in it binds here). ``star`` is set
    by a star import; ``declared`` collects ``global`` / ``nonlocal`` names (not local)."""

    def __init__(self):
        self.names: Set[str] = set()
        self.declared: Set[str] = set()
        self.star = False

    def scan(self, body) -> "_Bindings":
        for node in body:
            self.visit(node)
        self.names -= self.declared
        return self

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.names.add(node.id)

    def visit_Import(self, node):
        self.names.update((a.asname or a.name.split(".")[0]) for a in node.names)

    def visit_ImportFrom(self, node):
        for a in node.names:
            if a.name == "*":
                self.star = True
            else:
                self.names.add(a.asname or a.name)

    def _nested(self, node):
        self.names.add(node.name)
        for d in node.decorator_list:
            self.visit(d)
        if isinstance(node, ast.ClassDef):
            for b in list(node.bases) + [k.value for k in node.keywords]:
                self.visit(b)
        else:
            self._arguments(node.args)
            if node.returns is not None:
                self.visit(node.returns)

    def _arguments(self, args):
        for d in list(args.defaults) + [d for d in args.kw_defaults if d is not None]:
            self.visit(d)
        for a in _all_args(args):
            if a.annotation is not None:
                self.visit(a.annotation)

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _nested

    def visit_Lambda(self, node):
        self._arguments(node.args)

    def _comprehension(self, node):
        for n in ast.walk(node):            # only a walrus leaks out of a comprehension
            if isinstance(n, ast.NamedExpr):
                self.names.add(n.target.id)

    visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = _comprehension

    def visit_ExceptHandler(self, node):
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)

    def visit_Global(self, node):
        self.declared.update(node.names)

    visit_Nonlocal = visit_Global

    def visit_MatchAs(self, node):
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node):
        if node.name:
            self.names.add(node.name)

    def visit_MatchMapping(self, node):
        if node.rest:
            self.names.add(node.rest)
        self.generic_visit(node)


def _all_args(args) -> list:
    out = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
    return out + [a for a in (args.vararg, args.kwarg) if a is not None]


def _globals_assigned_in_functions(tree) -> Set[str]:
    """Names some function declares ``global`` and binds: module-level names once that function ran."""
    out: Set[str] = set()
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            b = _Bindings()
            for node in fn.body:
                b.visit(node)
            out |= b.declared & b.names
    return out


def _catches_name_error(handlers) -> bool:
    for h in handlers:
        types = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
        if any(isinstance(t, ast.Name) and t.id in ("NameError", "UnboundLocalError") for t in types):
            return True
    return False


# --------------------------------------------------------------------------- scopes
class _Scope:
    def __init__(self, kind: str, names: Iterable[str] = ()):
        self.kind = kind            # "module", "class", "function" or "comprehension"
        self.names: Set[str] = set(names)

    @property
    def ordered(self) -> bool:
        """Its bindings count only once they ran (module, class, comprehension); a function's are all local."""
        return self.kind != "function"


class _Checker:
    """Walks the cells in order; ``found`` collects the names read before they are bound."""

    def __init__(self, module_names: Set[str], star_anywhere: bool):
        self.module = _Scope("module")
        self.module_anywhere = module_names        # every module-level binding in the notebook
        self.star_anywhere = star_anywhere
        self.star_ran = False
        self.found: List[Unbound] = []
        self.cell: object = None
        self.chain: List[_Scope] = [self.module]
        self.quiet = 0                             # inside a try that catches NameError

    # ---- lookups
    def _known(self, name: str) -> bool:
        if name in BUILTIN_NAMES or name in KERNEL_NAMES:
            return True
        deferred = any(s.kind == "function" for s in self.chain)
        for i, scope in enumerate(reversed(self.chain)):
            if scope.kind == "class" and i > 0:     # a class body is seen only by code directly in it
                continue
            if scope.kind == "module":
                if deferred:
                    return name in scope.names or name in self.module_anywhere or self.star_anywhere
                return name in scope.names or self.star_ran
            if name in scope.names:
                return True
        return False

    def load(self, node: ast.Name):
        if not self.quiet and not self._known(node.id):
            self.found.append(Unbound(self.cell, node.lineno, node.id))

    def _stmt_scope(self) -> _Scope:
        return next(s for s in reversed(self.chain) if s.kind != "comprehension")

    def bind(self, name: str, scope: Optional[_Scope] = None):
        (scope or self.chain[-1]).names.add(name)

    def unbind(self, name: str):
        scope = self.chain[-1]
        if scope.ordered:
            scope.names.discard(name)

    # ---- expressions
    def expr(self, node):
        if node is None:
            return
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                self.load(node)
            elif isinstance(node.ctx, ast.Store):
                self.bind(node.id)
            else:                               # del x: x must be bound, then it is not
                self.load(node)
                self.unbind(node.id)
        elif isinstance(node, ast.NamedExpr):
            self.expr(node.value)
            self.bind(node.target.id, self._stmt_scope())
        elif isinstance(node, _FUNCTIONS):
            self.function(node)
        elif isinstance(node, _COMPREHENSIONS):
            self.comprehension(node)
        else:
            for child in ast.iter_child_nodes(node):
                self.expr(child)

    def target(self, node):
        """An assignment target: the reads in it (``d[k] = ...`` reads d and k), then its names are bound."""
        self.expr(node)

    def comprehension(self, node):
        gens = node.generators
        self.expr(gens[0].iter)                 # read in the enclosing scope
        self.chain.append(_Scope("comprehension"))
        try:
            for k, gen in enumerate(gens):
                if k:
                    self.expr(gen.iter)
                self.target(gen.target)
                for cond in gen.ifs:
                    self.expr(cond)
            if isinstance(node, ast.DictComp):
                self.expr(node.key)
                self.expr(node.value)
            else:
                self.expr(node.elt)
        finally:
            self.chain.pop()

    def function(self, node):
        """Decorators, defaults and annotations run now; the body runs at call time with its own locals."""
        is_lambda = isinstance(node, ast.Lambda)
        if not is_lambda:
            for d in node.decorator_list:
                self.expr(d)
        args = node.args
        for d in list(args.defaults) + [d for d in args.kw_defaults if d is not None]:
            self.expr(d)
        if not is_lambda:
            for a in _all_args(args):
                self.expr(a.annotation)
            self.expr(node.returns)
        body = [node.body] if is_lambda else node.body
        local = _Bindings()
        for stmt in body:
            local.visit(stmt)
        names = (local.names - local.declared) | {a.arg for a in _all_args(args)}
        self.chain.append(_Scope("function", names))
        try:
            if is_lambda:
                self.expr(node.body)
            else:
                self.block(node.body)
        finally:
            self.chain.pop()
        if not is_lambda:
            self.bind(node.name)

    def klass(self, node):
        for d in node.decorator_list:
            self.expr(d)
        for b in node.bases:
            self.expr(b)
        for k in node.keywords:
            self.expr(k.value)
        self.chain.append(_Scope("class"))
        try:
            self.block(node.body)
        finally:
            self.chain.pop()
        self.bind(node.name)

    # ---- statements
    def block(self, stmts):
        for stmt in stmts:
            self.stmt(stmt)

    def _branches(self, *bodies, before=None):
        """Run each body from the same bindings; afterwards a name bound in any of them counts as bound."""
        scope = self._stmt_scope()
        start = set(scope.names) if before is None else before
        union = set()
        for body in bodies:
            scope.names = set(start)
            body()
            union |= scope.names
        scope.names = union

    def _loop(self, stmt, head):
        scope = self._stmt_scope()
        if scope.ordered:                       # an earlier iteration may have bound what the body reads
            scope.names |= _Bindings().scan(stmt.body).names
        head()
        self.block(stmt.body)
        self.block(stmt.orelse)

    def stmt(self, node):
        if isinstance(node, ast.Expr):
            self.expr(node.value)
        elif isinstance(node, ast.Assign):
            self.expr(node.value)
            for t in node.targets:
                self.target(t)
        elif isinstance(node, ast.AugAssign):
            self.expr(node.value)
            if isinstance(node.target, ast.Name):
                self.load(node.target)
                self.bind(node.target.id)
            else:
                self.expr(node.target)
        elif isinstance(node, ast.AnnAssign):
            self.expr(node.annotation)
            self.expr(node.value)
            if node.value is not None or not isinstance(node.target, ast.Name):
                self.target(node.target)        # ``x: int`` alone binds nothing
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            self._loop(node, lambda: (self.expr(node.iter), self.target(node.target)))
        elif isinstance(node, ast.While):
            self._loop(node, lambda: self.expr(node.test))
        elif isinstance(node, ast.If):
            self.expr(node.test)
            self._branches(lambda: self.block(node.body), lambda: self.block(node.orelse))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                self.expr(item.context_expr)
                if item.optional_vars is not None:
                    self.target(item.optional_vars)
            self.block(node.body)
        elif isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
            self.try_(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.function(node)
        elif isinstance(node, ast.ClassDef):
            self.klass(node)
        elif isinstance(node, ast.Import):
            for a in node.names:
                self.bind(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name == "*":
                    self.star_ran = True
                else:
                    self.bind(a.asname or a.name)
        elif isinstance(node, ast.Delete):
            for t in node.targets:
                self.expr(t)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            pass
        elif type(node).__name__ == "Match":
            self.match(node)
        else:                                   # Return, Raise, Assert, Pass, Break, Continue
            for child in ast.iter_child_nodes(node):
                self.expr(child)

    def try_(self, node):
        scope = self._stmt_scope()
        start = set(scope.names)
        quiet = _catches_name_error(node.handlers)
        self.quiet += quiet
        try:
            self.block(node.body)
        finally:
            self.quiet -= quiet
        after_body = set(scope.names)

        def handler(h):
            def run():
                self.expr(h.type)
                if h.name:
                    self.bind(h.name, scope)
                self.block(h.body)
                if h.name:
                    self.unbind(h.name)         # Python deletes the ``as`` name after the handler
            return run

        # a handler may run after any part of the body: start it from what the body bound (generous)
        self._branches(lambda: self.block(node.orelse), *[handler(h) for h in node.handlers],
                       before=after_body | start)
        self.block(node.finalbody)

    def match(self, node):
        self.expr(node.subject)

        def case(c):
            def run():
                for n in ast.walk(c.pattern):
                    if isinstance(n, ast.expr):
                        self.expr(n)            # value patterns read names (Color.RED)
                    name = getattr(n, "name", None) or getattr(n, "rest", None)
                    if isinstance(name, str):
                        self.bind(name)
                self.expr(c.guard)
                self.block(c.body)
            return run

        self._branches(*[case(c) for c in node.cases], lambda: None)

    # ---- a cell
    def run_cell(self, key, tree):
        self.cell = key
        self.chain = [self.module]
        self.block(tree.body)


def undefined_names(cells: Iterable[Tuple[object, str]]) -> List[Unbound]:
    """Every name read before it is bound, as :class:`Unbound` (cell key, line, name), in cell and line order.

    ``cells`` are ``(key, source)`` pairs of the code cells in run order (:func:`code_cells` gives them for a
    notebook). The scoping rules are in the module docstring; in short, module-level code must bind a name in an
    earlier cell or earlier in its own, while a function or lambda body needs only a binding anywhere in the
    notebook, because it runs when it is called."""
    cells = list(cells)
    parsed: List[Tuple[object, ast.Module]] = []
    found: List[Unbound] = []
    for key, src in cells:
        py = _python_source(src)
        if py is None:
            continue
        try:
            parsed.append((key, ast.parse(py)))
        except SyntaxError as exc:
            found.append(Unbound(key, exc.lineno or 0, "<syntax>"))
    module_names: Set[str] = set()
    star = False
    for _, tree in parsed:
        b = _Bindings().scan(tree.body)
        module_names |= b.names | _globals_assigned_in_functions(tree)
        star = star or b.star
    checker = _Checker(module_names, star)
    for key, tree in parsed:
        checker.run_cell(key, tree)
    order = {key: i for i, (key, _) in enumerate(cells)}
    unique = list(dict.fromkeys(found + checker.found))     # a name read twice on one line is one problem
    return sorted(unique, key=lambda u: (order.get(u.cell, 0), u.line))
