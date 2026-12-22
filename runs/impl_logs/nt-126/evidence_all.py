"""Runs the NT-126 evidence scripts one after another in one process (one start of the machine's gate):
vac_overflow_sign.py, pnl_flat_window.py, init_terms.py (tiny and default).

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-126/evidence_all.py [script ...]
"""
from __future__ import annotations

import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = {"vac_overflow_sign.py": [], "pnl_flat_window.py": [], "init_terms.py": ["tiny", "default"]}

if __name__ == "__main__":
    chosen = sys.argv[1:] or list(RUNS)
    for script in chosen:
        t0 = time.perf_counter()
        sys.argv = [script] + RUNS[script]
        print(f"#### {script} {RUNS[script]}", flush=True)
        runpy.run_path(str(HERE / script), run_name="__main__")
        print(f"#### {script}: {time.perf_counter() - t0:.0f} s", flush=True)
