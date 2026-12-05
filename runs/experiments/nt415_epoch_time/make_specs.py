"""NT-415: write one scenario YAML per arm (a timing run; no SPEC, no verdict).

Every arm trains nt107_nt395_s2's `control` cell on fold -4, seed 0 (fast path), with its full stored configuration
(`config.yaml` of that cell) as overrides, so the code version is the only difference besides the switch under test:

- A  today's code, MONITOR_MODE on (the default);
- B  today's code, MONITOR_MODE off;
- C  006d0d20's code (funnel_night_v1), the same configuration minus the fields that code lacks;

EPOCHS 6 and EARLY 99, so early stopping cannot end a run before epoch 6. The run-specific path fields
(ARTIFACTS_DIR, MODEL_PATH, SCALER_PATH), FOLD_INDEX and SEED are left to the engine.

Run: python make_specs.py   (writes specs/<arm>.yaml next to this file)
"""
import json
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PY = "C:/Users/Step/miniforge3/envs/nt/python"
NEW = Path("D:/Разобрать/nt/nt_exp_415")
OLD = Path("D:/Разобрать/nt/nt_exp_415_old")
SRC_CELL = Path("D:/Разобрать/nt/nt_exp_s2/runs/scenarios/nt107_nt395_s2/"
                "20261205T064921Z-c0d9ba12-a5f4f795-control__f-4__s0-0e7188/config.yaml")
DROP = {"ARTIFACTS_DIR", "MODEL_PATH", "SCALER_PATH", "FOLD_INDEX", "SEED"}


def fields(wt: Path):
    code = ("import json, dataclasses; from neural_trade.core.config import Config; c = Config(); "
            "print(json.dumps(sorted(k for k in vars(c) if k.isupper()) if not dataclasses.is_dataclass(c) "
            "else sorted(f.name for f in dataclasses.fields(c))))")
    out = subprocess.run([PY, "-c", code], capture_output=True, text=True, check=True,
                         env={"PYTHONPATH": str(wt / "src"), "CUDA_VISIBLE_DEVICES": "-1",
                              "SYSTEMROOT": "C:\\Windows", "PATH": "C:\\Windows\\system32"})
    return set(json.loads(out.stdout.strip().splitlines()[-1]))


cfg = yaml.safe_load(SRC_CELL.read_text(encoding="utf-8"))
base = {k: v for k, v in cfg.items() if k not in DROP}
base.update(EPOCHS=6, EARLY=99)
new_f, old_f = fields(NEW), fields(OLD)
missing_new = sorted(set(base) - new_f)
assert not missing_new, missing_new
dropped_old = sorted(set(base) - old_f)
print("fields 006d0d20 lacks (dropped in C):", dropped_old)
arms = {
    "A": (NEW, dict(base, MONITOR_MODE="on")),
    "B": (NEW, dict(base, MONITOR_MODE="off")),
    "C": (OLD, {k: v for k, v in base.items() if k in old_f}),
}
(HERE / "specs").mkdir(exist_ok=True)
for arm, (wt, ov) in arms.items():
    spec = {"schema_version": 1, "name": f"nt415_{arm}",
            "description": f"NT-415 timing arm {arm} (nt107_nt395_s2 control, fold -4, seed 0, 6 epochs)",
            "base_config": (wt / "configs/default.yaml").as_posix(), "overrides": ov,
            "variants": {"control": {}}, "folds": [-4], "seeds": [0],
            "strategy": {"name": "calibrated_quantile", "params": {}}, "backtest": {},
            "run": {"calibrate": True, "save_artifacts": True}}
    with open(HERE / "specs" / f"{arm}.yaml", "w", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(spec, fh, sort_keys=False, allow_unicode=True)
    print("wrote", arm, len(ov), "overrides")
json.dump({"dropped_in_C": dropped_old}, open(HERE / "specs" / "dropped.json", "w"), indent=1)
sys.exit(0)
