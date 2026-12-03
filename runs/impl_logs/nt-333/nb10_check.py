"""Execute a COPY of notebook 10 (attach mode, CPU, no training) on a given run directory and print the cell outputs of
the "State and alarms" cell, to check the new thresholds line. The committed notebook is not touched; the executed copy
goes to the scratch folder. Usage: python nb10_check.py <worktree> <run dir> <out .ipynb>"""
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

WT, RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONPATH"] = str(WT / "src")
nb = nbformat.read(str(WT / "notebooks" / "10_live_training_panel.ipynb"), as_version=4)
first = next(c for c in nb.cells if c.cell_type == "code")
first.source += f"\nRUN_DIR = {str(RUN)!r}\nRUNS_DIR = {str(RUN.parent)!r}\n"
NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(WT / "notebooks")}}).execute()
nbformat.write(nb, str(OUT))
for i, c in enumerate(nb.cells):
    if c.cell_type == "code" and "thresholds:" in c.source:
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                print(f"cell {i} {o['name']}: {o['text'].strip()}")
            elif o.get("output_type") == "error":
                print(f"cell {i} ERROR {o.get('ename')}: {o.get('evalue')}")
errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
print("errors in the executed copy:", len(errors))
