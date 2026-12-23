"""Check the saved notebooks: errors, stderr, empty figure panels, unexecuted cells, missing figures, unbound names.

    python scripts/notebooks/check.py                  # every notebook in notebooks/
    python scripts/notebooks/check.py 01 04            # full name, number prefix, or a path to an .ipynb

Per notebook it prints the file size, then every saved plotly figure (cell, title, trace count, empty
panels, and any 'not logged' / 'no trades' notes the figure writes on itself), every error output,
every stderr stream, and every code cell without an execution count (built but never executed). The
outputs held in the widgets' saved state (``metadata.widgets``, which `execute.py` stores) are read
like cell outputs: a widget's error, stderr or empty panel fails the check too.

Two checks read the code rather than the outputs:

- **Missing figures** (NT-138): a cell whose code surely calls ``.show()`` N times must hold at least N saved
  figures (plotly or image outputs). Only calls that surely run once are counted: expression statements at the
  cell's top level or inside a ``with`` block; a call inside an ``if``, a loop, a ``try``, a function or a
  conditional expression may show none or several. A cell that saved an error, or was never executed, is
  reported for that and not again here.
- **Unbound names** (NT-343): every name a cell reads before any cell binds it (a NameError waiting to happen),
  by ``notebook_names.undefined_names``; its docstring has the scoping rules.

Exit 1 if any notebook has an error, a stderr stream, an empty panel, an unexecuted code cell, a missing
figure or an unbound name, or is larger than MAX_BYTES (5 MB, the per-notebook limit of D-013); exit 0 when
all are clean. It only reads the files: nothing is executed.

A clean check does not replace looking at the figures (render.py): it cannot see a panel that is
drawn but wrong.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NB_DIR = REPO / "notebooks"
if str(REPO / "src") not in sys.path:   # this checkout's neural_trade (a worktree's own), not the installed one
    sys.path.insert(0, str(REPO / "src"))

sys.path.insert(0, str(Path(__file__).resolve().parent))   # the sibling notebook_names.py
from notebook_names import _python_source, code_cells, undefined_names  # noqa: E402

PLOTLY = "application/vnd.plotly.v1+json"
NOTE_MARKERS = ("not logged", "nothing to", "needs the")
MAX_BYTES = 5_000_000   # per-notebook size limit (D-013), decimal MB like the printed sizes; at the limit is fine


def resolve(names, nb_dir: Path = NB_DIR) -> list[Path]:
    """Notebook files from full names, number prefixes or paths; every notebook in nb_dir when empty."""
    every = sorted(nb_dir.glob("*.ipynb"))
    if not names:
        return every
    out = []
    for arg in names:
        if Path(arg).is_file():
            out.append(Path(arg))
            continue
        stem = Path(arg).stem
        hits = [p for p in every if p.stem == stem] or [p for p in every if p.stem.startswith(stem)]
        if len(hits) != 1:
            raise SystemExit(f"unknown or ambiguous notebook {arg!r}; one of: {', '.join(p.stem for p in every)}")
        out.append(hits[0])
    return out


def _text(value) -> str:
    return value if isinstance(value, str) else "".join(value)


@dataclass
class Figure:
    cell: object        # a code cell's index, or "widget <model id>" for a figure held in a widget's state
    title: str
    traces: int
    empty: list
    notes: list


@dataclass
class Report:
    path: Path
    size: int
    figures: list = field(default_factory=list)
    errors: list = field(default_factory=list)      # (cell or widget, "Ename: evalue")
    stderr: list = field(default_factory=list)      # (cell, text)
    unexecuted: list = field(default_factory=list)  # cell indices
    missing_figures: list = field(default_factory=list)   # (cell, figures its .show() calls promise, figures saved)
    unbound: list = field(default_factory=list)     # notebook_names.Unbound: names read before they are bound

    @property
    def empty(self) -> list:
        return [f for f in self.figures if f.empty]

    @property
    def too_large(self) -> bool:
        return self.size > MAX_BYTES

    @property
    def ok(self) -> bool:
        return not (self.errors or self.stderr or self.empty or self.unexecuted or self.too_large
                    or self.missing_figures or self.unbound)

    def lines(self) -> list[str]:
        size_flag = f"  <-- TOO LARGE: {self.size:,} bytes, limit {MAX_BYTES:,} (D-013)" if self.too_large else ""
        out = [f"==== {self.path.name}  {self.size / 1e6:.1f} MB{size_flag}"]
        for f in self.figures:
            flag = "  <-- EMPTY PANEL" if f.empty else ""
            notes = f" notes={f.notes}" if f.notes else ""
            out.append(f"  [{f.cell}] fig {f.title[:70]!r} traces={f.traces} empty={f.empty}{notes}{flag}")
        out += [f"  [{c}] ERROR {text[:300]}" for c, text in self.errors]
        out += [f"  [{c}] STDERR {text[:300]!r}" for c, text in self.stderr]
        out += [f"  [{c}] NOT EXECUTED (no execution count)" for c in self.unexecuted]
        out += [f"  [{c}] MISSING FIGURE: its code shows {want} figure{'s' if want != 1 else ''}, "
                f"{have} saved" for c, want, have in self.missing_figures]
        out += [f"  [{u.cell}] UNBOUND NAME {u.name!r} at line {u.line}: no earlier cell binds it"
                if u.name != "<syntax>" else f"  [{u.cell}] SYNTAX ERROR at line {u.line}" for u in self.unbound]
        out.append(f"  figures={len(self.figures)} errors={len(self.errors)} stderr={len(self.stderr)} "
                   f"empty_panels={len(self.empty)} unexecuted={len(self.unexecuted)} "
                   f"missing_figures={len(self.missing_figures)} unbound={len(self.unbound)} "
                   f"too_large={int(self.too_large)}  {'OK' if self.ok else 'FAIL'}")
        return out


WIDGET_STATE = "application/vnd.jupyter.widget-state+json"


def _scan_outputs(rep: Report, where, outputs) -> None:
    """Add the errors, stderr streams and plotly figures of one list of saved outputs to ``rep``;
    ``where`` is the code cell's index or, for an output held in a widget's state, ``widget <model id>``."""
    import plotly.graph_objects as go

    from neural_trade.visualization.theme import empty_panels

    for out in outputs:
        kind = out.get("output_type")
        if kind == "error":
            rep.errors.append((where, f"{out.get('ename')}: {out.get('evalue', '')}"))
        elif kind == "stream" and out.get("name") == "stderr":
            rep.stderr.append((where, _text(out.get("text", ""))))
        spec = out.get("data", {}).get(PLOTLY)
        if spec is None:
            continue
        try:
            fig = go.Figure(spec)
        except Exception as exc:  # a figure plotly cannot load is as broken as an error output
            rep.errors.append((where, f"saved figure does not load: {type(exc).__name__}: {exc}"))
            continue
        title = re.sub(r"<[^>]+>", " ", fig.layout.title.text or "").split("  ")[0].strip()
        notes = [a.text for a in fig.layout.annotations
                 if a.text and (any(m in a.text for m in NOTE_MARKERS) or a.text == "no trades")]
        rep.figures.append(Figure(where, title, len(fig.data), empty_panels(fig), notes))


def sure_shows(source: str) -> int:
    """How many ``.show()`` calls surely run, once each, when the cell runs: expression statements at the cell's top
    level or inside a ``with`` block. A call under ``if``, a loop, ``try``, a function or a conditional expression
    may run never or many times, so it is not counted; neither is a cell that does not parse."""
    import ast

    py = _python_source(source)
    try:
        tree = ast.parse(py) if py is not None else None
    except SyntaxError:
        tree = None
    if tree is None:
        return 0

    def count(body) -> int:
        n = 0
        for stmt in body:
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                n += count(stmt.body)
            elif (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                  and isinstance(stmt.value.func, ast.Attribute) and stmt.value.func.attr == "show"):
                n += 1
        return n

    return count(tree.body)


def _saved_figures(outputs) -> int:
    return sum(1 for o in outputs
               if PLOTLY in o.get("data", {}) or any(k.startswith("image/") for k in o.get("data", {})))


def widget_outputs(nb: dict) -> list:
    """(model id, saved outputs) of every widget in the notebook's saved widget state that holds outputs
    (an ``Output`` widget: what a button callback or a background thread wrote into it, which is NOT in
    any cell's ``outputs``). Empty when the notebook was saved without its widget state."""
    state = ((nb.get("metadata") or {}).get("widgets") or {}).get(WIDGET_STATE) or {}
    found = []
    for model_id, model in (state.get("state") or {}).items():
        outs = (model.get("state") or {}).get("outputs")
        if outs:
            found.append((model_id, outs))
    return found


def check_notebook(path) -> Report:
    """Read one saved notebook and collect what check.py reports: the outputs of its code cells and the
    outputs held in its widgets' saved state (NT-034: a failure inside a button callback or a background
    thread only ever reaches an Output widget, never a cell)."""
    path = Path(path)
    nb = json.loads(path.read_text(encoding="utf-8"))
    rep = Report(path=path, size=path.stat().st_size)
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        outputs = cell.get("outputs", [])
        unexecuted = cell.get("execution_count") is None and _text(cell.get("source", "")).strip()
        if unexecuted:
            rep.unexecuted.append(i)
        _scan_outputs(rep, i, outputs)
        failed = any(o.get("output_type") == "error" for o in outputs)
        if not (unexecuted or failed):        # those already fail the check: not reported twice
            want, have = sure_shows(_text(cell.get("source", ""))), _saved_figures(outputs)
            if have < want:
                rep.missing_figures.append((i, want, have))
    for model_id, outs in widget_outputs(nb):
        _scan_outputs(rep, f"widget {model_id[:8]}", outs)
    rep.unbound = undefined_names(code_cells(nb))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="notebooks (full name, number prefix or path); default: all")
    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    reports = [check_notebook(p) for p in resolve(args.names)]
    for rep in reports:
        print("\n".join(rep.lines()))
    bad = [r.path.name for r in reports if not r.ok]
    n_figs = sum(len(r.figures) for r in reports)
    print(f"{len(reports)} notebook(s), {n_figs} figures: " + (f"FAIL in {', '.join(bad)}" if bad else "all clean"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
