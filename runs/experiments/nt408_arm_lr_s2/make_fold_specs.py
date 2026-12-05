"""nt408_arm_lr_s2: write the per-fold copies of configs/scenarios/nt408_arm_lr_s2.yaml (SPEC "Folds").

Each copy equals the scenario except `folds: [f]` and an absolute `base_config`, so the engine (variant-major, no cell
filter) runs one fold's four new cells in turn and a stop by the budget rule leaves complete folds. The scenario name,
the variants and every override are unchanged, so the cells are the scenario's own cells (same configuration hashes
and run ids); `scenario plan` on the full YAML lists them.

It first checks the reuse condition of SPEC "The LR 1e-3 cells are reused" on the two scenario files: the base config,
every override, the seeds, the strategy, the backtest and the run block equal nt107_nt395_s2's, and each variant equals
nt107_nt395_s2's arm of the same normaliser (control, window_sigma) except for LR.

Run: python make_fold_specs.py   (writes fold_specs/fold<f>.yaml next to this file)
"""
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
SRC = WT / "configs/scenarios/nt408_arm_lr_s2.yaml"
S2 = WT / "configs/scenarios/nt107_nt395_s2.yaml"
text = SRC.read_text(encoding="utf-8")
spec = yaml.safe_load(text)
s2 = yaml.safe_load(S2.read_text(encoding="utf-8"))

# the reuse condition, on the scenario files
for key in ("base_config", "overrides", "seeds", "strategy", "backtest", "run"):
    assert spec[key] == s2[key], f"{key} differs from nt107_nt395_s2's"
assert spec["folds"] == [-10, -6, -2, -8, -4, -9, -5] and set(spec["folds"]) <= set(s2["folds"])
ARM_OF = {"control_lr5e4": "control", "control_lr2p5e4": "control",
          "window_sigma_lr5e4": "window_sigma", "window_sigma_lr2p5e4": "window_sigma"}
LR_OF = {"control_lr5e4": 5e-4, "control_lr2p5e4": 2.5e-4, "window_sigma_lr5e4": 5e-4, "window_sigma_lr2p5e4": 2.5e-4}
assert list(spec["variants"]) == list(ARM_OF), list(spec["variants"])
for name, params in spec["variants"].items():
    base = dict(s2["variants"][ARM_OF[name]])
    # PREFLIGHT may only be the SPEC's overfit exception ("warn"), set after preflight_check.py found it
    assert params.get("PREFLIGHT", "warn") == "warn", (name, params)
    assert {k: v for k, v in params.items() if k not in ("LR", "PREFLIGHT")} == base, (name, params, base)
    assert float(params["LR"]) == LR_OF[name], (name, params)
print("reuse condition on the scenario files: holds")

assert text.count("base_config: ../default.yaml\n") == 1 and len(re.findall(r"^folds: \[.*\]$", text, re.M)) == 1
out = HERE / "fold_specs"
out.mkdir(exist_ok=True)
for f in spec["folds"]:
    t = text.replace("base_config: ../default.yaml\n", f"base_config: {(WT / 'configs/default.yaml').as_posix()}\n")
    t = re.sub(r"^folds: \[.*\]$", f"folds: [{f}]", t, flags=re.M)
    s = yaml.safe_load(t)
    assert s["folds"] == [f]
    assert {k: v for k, v in s.items() if k not in ("folds", "base_config")} == \
           {k: v for k, v in spec.items() if k not in ("folds", "base_config")}
    with open(out / f"fold{f}.yaml", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(t)
    print("wrote", out / f"fold{f}.yaml")
