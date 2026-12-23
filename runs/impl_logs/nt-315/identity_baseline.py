"""NT-315 identity proof: for every configs/scenarios/*.yaml (and configs/compares/*.yaml), the spec hash, the
settings hash, every cell key, its config hash and its run name. Run once on the base source and once on the branch
(PYTHONPATH picks the source); compare the two JSON files.

    python identity_baseline.py <repo root> <out.json>
"""
import json
import sys
from pathlib import Path

import neural_trade  # noqa: F401
from neural_trade.experiments.runner import cell_run_name
from neural_trade.experiments.scenario import Scenario, config_hash

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
doc = {"source": neural_trade.__file__, "scenarios": {}, "compares": {}}
for path in sorted((repo / "configs" / "scenarios").glob("*.yaml")):
    try:
        sc = Scenario.from_yaml(path)
        cells = {}
        for cell, cfg in sc.validate():
            cells[cell.key] = {"config_hash": config_hash(cfg), "run_name": cell_run_name(sc.name, cell.key)}
        doc["scenarios"][path.name] = {"spec_hash": sc.spec_hash, "settings_hash": sc.settings_hash,
                                       "to_dict": sc.to_dict(), "settings": sc.settings(), "cells": cells}
    except Exception as exc:  # a spec that does not build on this machine: record the error text
        doc["scenarios"][path.name] = {"error": f"{type(exc).__name__}: {exc}"}
try:
    from neural_trade.experiments.comparator import CompareSpec

    for path in sorted((repo / "configs" / "compares").glob("*.yaml")):
        try:
            cs = CompareSpec.from_yaml(path)
            doc["compares"][path.name] = {"spec_hash": cs.spec_hash, "to_dict": cs.to_dict()}
        except Exception as exc:
            doc["compares"][path.name] = {"error": f"{type(exc).__name__}: {exc}"}
except ImportError as exc:
    doc["compares"] = {"error": str(exc)}
out.write_text(json.dumps(doc, indent=1, sort_keys=True, default=str), encoding="utf-8")
n_cells = sum(len(v.get("cells", {})) for v in doc["scenarios"].values())
n_err = sum("error" in v for v in doc["scenarios"].values())
print(f"{len(doc['scenarios'])} scenario specs ({n_err} not buildable), {n_cells} cells, "
      f"{len(doc['compares'])} compare specs -> {out}")
