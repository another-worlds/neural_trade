"""NT-063 / NT-324 / NT-437 (3) identity proof: for every configs/scenarios/*.yaml, the spec hash, the settings hash,
the normalised spec, every cell key with its config hash and its run name; and for every stored spec of the run store
that git tracks (``runs/**/specs/<spec hash>.json``, read with ``git show`` so a worktree without runs/ on disk works),
the spec hash recomputed from the stored JSON. Run once on the base source and once on the branch (PYTHONPATH picks
the source); compare the two JSON files with identity_diff.py.

    python identity_baseline.py <repo root> <git ref for the stored specs> <out.json>
"""
import json
import subprocess
import sys
from pathlib import Path

import neural_trade  # noqa: F401
from neural_trade.experiments.runner import cell_run_name
from neural_trade.experiments.scenario import Scenario, config_hash

repo, ref, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
doc = {"source": neural_trade.__file__, "scenarios": {}, "stored": {}}
for path in sorted((repo / "configs" / "scenarios").glob("*.yaml")):
    try:
        sc = Scenario.from_yaml(path)
        cells = {}
        for cell, cfg in sc.validate():
            cells[cell.key] = {"config_hash": config_hash(cfg), "run_name": cell_run_name(sc.name, cell.key)}
        doc["scenarios"][path.name] = {"spec_hash": sc.spec_hash, "settings_hash": sc.settings_hash,
                                       "to_dict": sc.to_dict(), "settings": sc.settings(), "cells": cells,
                                       "cell_order": [c.key for c in sc.cells()]}
    except Exception as exc:  # a spec that does not build on this machine: record the error text
        doc["scenarios"][path.name] = {"error": f"{type(exc).__name__}: {exc}"}

listing = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "--name-only", ref, "runs"], capture_output=True,
                         text=True, encoding="utf-8", check=True).stdout.splitlines()
for name in sorted(p for p in listing if "/specs/" in p and p.endswith(".json")):
    text = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{name}"], capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout
    try:
        stored = json.loads(text)
        sc = Scenario.from_dict(stored, source=name)
        doc["stored"][name] = {"stem": Path(name).stem, "spec_hash": sc.spec_hash, "settings_hash": sc.settings_hash}
    except Exception as exc:
        doc["stored"][name] = {"stem": Path(name).stem, "error": f"{type(exc).__name__}: {exc}"}

out.write_text(json.dumps(doc, indent=1, sort_keys=True, default=str), encoding="utf-8")
n_cells = sum(len(v.get("cells", {})) for v in doc["scenarios"].values())
n_err = sum("error" in v for v in doc["scenarios"].values())
n_match = sum(v.get("spec_hash") == v["stem"] for v in doc["stored"].values())
print(f"{len(doc['scenarios'])} scenario specs ({n_err} not buildable), {n_cells} cells; "
      f"{len(doc['stored'])} stored specs, {n_match} whose recomputed spec hash equals their file name -> {out}")
