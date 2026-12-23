"""Apply one mutation at a time, run the tests that must catch it, restore the file. Prints CAUGHT / MISSED."""
import subprocess, sys
from pathlib import Path
W = Path(sys.argv[1]); PY = sys.executable
M = [
 ("names: comprehension targets bound in the enclosing scope", "scripts/notebooks/notebook_names.py",
  '        self.chain.append(_Scope("comprehension"))\n        try:', '        self.chain.append(self._stmt_scope())\n        try:',
  "tests/test_notebook_names.py"),
 ("names: function bodies checked in cell order (no deferral)", "scripts/notebooks/notebook_names.py",
  "                    return name in scope.names or name in self.module_anywhere or self.star_anywhere",
  "                    return name in scope.names", "tests/test_notebook_names.py"),
 ("check: .show() under if counted", "scripts/notebooks/check.py",
  "            if isinstance(stmt, (ast.With, ast.AsyncWith)):", "            if isinstance(stmt, (ast.With, ast.AsyncWith, ast.If)):",
  "tests/test_notebook_tooling.py"),
 ("check: missing figures reported for an errored cell", "scripts/notebooks/check.py",
  "        if not (unexecuted or failed):", "        if not unexecuted:", "tests/test_notebook_tooling.py"),
 ("session: a finished session may start again", "src/neural_trade/notebook/session.py",
  "        if self._thread is not None:\n", "        if self.running:\n", "tests/test_training_session_once.py"),
 ("session: a used run directory is accepted", "src/neural_trade/notebook/session.py",
  '(Path(run_dir) / "metrics.jsonl").exists():', '(Path(run_dir) / "metrics.jsonl").exists() and False:', "tests/test_training_session_once.py"),
 ("evidence: any id in EXTERNAL_RUNS.md declares", "scripts/check_run_evidence.py",
  "            external = declared_ids(top / EXTERNAL)", "            external = cited_ids(top / EXTERNAL)", "tests/test_run_evidence.py"),
 ("evidence: an untracked EXTERNAL_RUNS.md is used", "scripts/check_run_evidence.py",
  "        if EXTERNAL in tracked:", "        if True:", "tests/test_run_evidence.py"),
 ("thin: unknown parameters not checked", "tests/test_notebooks_thin.py",
  "    unknown = sorted(set(params) - parameter_names(nb))", "    unknown = []", "tests/test_notebooks_thin.py"),
 ("edge: nothing stopped after the call", "src/neural_trade/visualization/leaderboard_fig.py",
  "                if job is not None:\n                    job.terminate()", "                if job is not None:\n                    pass",
  "tests/test_edge_screenshot.py"),
 ("edge: profile scan stops nothing", "src/neural_trade/visualization/leaderboard_fig.py",
  "            found.setdefault(pid, _start_mark(pid))\n            _kill(pid)",
  "            found.setdefault(pid, _start_mark(pid))", "tests/test_edge_screenshot.py"),
 ("edge: a call with a job still lists processes", "src/neural_trade/visualization/leaderboard_fig.py",
  "                if job is None:                     # no job", "                if True:                     # no job",
  "tests/test_edge_screenshot.py"),
 ("check: image outputs not counted as figures", "scripts/notebooks/check.py",
  " or any(k.startswith(\"image/\") for k in o.get(\"data\", {})))", ")", "tests/test_notebook_tooling.py"),
]
only = sys.argv[2:] 
for i, (what, rel, a, b, test) in enumerate(M):
    if only and str(i) not in only:
        continue
    p = W / rel; src = p.read_text(encoding="utf-8")
    assert src.count(a) == 1, (what, a)
    p.write_text(src.replace(a, b), encoding="utf-8", newline="\n") if False else open(p, "w", encoding="utf-8", newline="\n").write(src.replace(a, b))
    try:
        r = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", "-n", "0", test, "-m", "not slow"],
                           cwd=W, capture_output=True, text=True, encoding="utf-8", errors="replace")
        last = [l for l in r.stdout.splitlines() if " passed" in l or " failed" in l][-1:]
        print(f"[{i}] {'CAUGHT' if r.returncode else 'MISSED'}  {what}: {last}", flush=True)
    finally:
        open(p, "w", encoding="utf-8", newline="\n").write(src)
