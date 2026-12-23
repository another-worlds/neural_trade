"""One-cell scenario files of ind_skip_s2 and their queue lines. python make_cells.py -> cell_specs/*.yaml, queue_lines.jsonl"""
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
ORDER = ["A-6", "B-8", "A-2", "A-9", "B-6", "A-4", "control A-6", "A-10", "B-10", "A-7", "B-9", "A-3", "A-8", "B-7", "A-5", "control B-8"]
SRC = {"A": "funnel_night_v1_screen", "B": "funnel_night_v1_confirm"}
lines = []
for name in ORDER:
    arm, cell = ("control", name.split()[1]) if name.startswith("control") else ("ind_skip", name)
    base = yaml.safe_load(open(WT / f"configs/scenarios/{SRC[cell[0]]}.yaml", encoding="utf-8"))
    spec = dict(schema_version=1, name="ind_skip_s2", description="NT-450: the direction skip reads 19 indicators (SPEC.md). One cell.",
                base_config=(WT / "configs/default.yaml").as_posix(), overrides=base["overrides"],
                variants={f"{arm}_{cell[0]}": {} if arm == "control" else {"PLUGINS_DIR": (HERE / "plugin").as_posix()}},
                folds=[int(cell[1:])], seeds=[0], strategy=base["strategy"], backtest={}, run=dict(calibrate=True, save_artifacts=True))
    f = HERE / f"cell_specs/{arm}_{cell}.yaml"
    f.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True), encoding="utf-8")
    lines.append(json.dumps(dict(id=f"{arm}_{cell}", study="ind_skip_s2", est_min=7, timeout_min=45, spec=f.as_posix(), max_commit=55), ensure_ascii=False))
(HERE / "queue_lines.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(len(lines), "cells")
