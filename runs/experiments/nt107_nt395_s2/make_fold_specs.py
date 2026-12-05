"""nt107_nt395_s2: write the per-fold copies of configs/scenarios/nt107_nt395_s2.yaml (SPEC "Folds").

Each copy equals the scenario except `folds: [f]` and an absolute `base_config`, so the engine (variant-major, no
cell filter) runs one fold's three arms in turn and a stop by the budget rule leaves complete folds. The scenario name,
the variants and every override are unchanged, so the cells are the scenario's own cells (same configuration hashes
and run ids); `scenario plan` on the full YAML lists them.

Run: python make_fold_specs.py   (writes fold_specs/fold-<f>.yaml next to this file)
"""
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
SRC = WT / "configs/scenarios/nt107_nt395_s2.yaml"
text = SRC.read_text(encoding="utf-8")
spec = yaml.safe_load(text)
folds = spec["folds"]
assert text.count("base_config: ../default.yaml\n") == 1 and len(re.findall(r"^folds: \[.*\]$", text, re.M)) == 1
out = HERE / "fold_specs"
out.mkdir(exist_ok=True)
for f in folds:
    t = text.replace("base_config: ../default.yaml\n", f"base_config: {(WT / 'configs/default.yaml').as_posix()}\n")
    t = re.sub(r"^folds: \[.*\]$", f"folds: [{f}]", t, flags=re.M)
    s = yaml.safe_load(t)
    assert s["folds"] == [f]
    assert {k: v for k, v in s.items() if k not in ("folds", "base_config")} == \
           {k: v for k, v in spec.items() if k not in ("folds", "base_config")}
    with open(out / f"fold{f}.yaml", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(t)
    print("wrote", out / f"fold{f}.yaml")
