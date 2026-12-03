"""NT-326 repair round 2: the second merge of remediation/plan (e4017ad7) leaves the census's numbers unchanged.

The calibration, the fresh-draw target and the defect battery were measured on the code of eaf09f91 (the wiring
commit a6ab026f only changed the thresholds path). This re-measures the reference default under the census seed
(k = 0), as the calibration measured it (scripts/calibrate_preflight.py measure_one's call), on the merged head and
compares every number with the calibration's stored draw.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python merge_spot_check.py <worktree>
"""
import json
import math
import sys
from pathlib import Path

import neural_trade  # noqa: F401

from neural_trade.core.config import Config
from neural_trade.registries import load_all
from neural_trade.training import preflight_maths as pm

WT = Path(sys.argv[1])
CAL = WT / "runs/impl_logs/nt-326/calibration_v4"
index = json.loads((CAL / "configs.json").read_text(encoding="utf-8"))
key = next(k for k, v in index.items() if "configs/default.yaml" in v)
cfg = Config.from_dict(json.loads((CAL / "cfg" / f"{key}.json").read_text(encoding="utf-8")))
load_all(cfg, strict=False)
seed = json.loads((CAL / "draws.json").read_text(encoding="utf-8"))["seeds"][0]
old = json.loads((CAL / "measurements" / f"{key}_d0.json").read_text(encoding="utf-8"))
new = json.loads(json.dumps(pm.measure(cfg, steps=10, seed=seed), default=str))


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if k not in ("timings", "seconds", "wall_seconds"):
                yield from leaves(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, float(x)


a, b = dict(leaves(old)), dict(leaves(new))
common = sorted(set(a) & set(b))
worst = max(((abs(a[p] - b[p]) / max(abs(a[p]), abs(b[p]), 1e-12), p) for p in common
             if math.isfinite(a[p]) and math.isfinite(b[p])), default=(0.0, ""))
print(f"default (key {key}) under seed {seed}: {len(common)} numbers compared, "
      f"{len(set(a) ^ set(b))} present in one only; largest relative difference {worst[0]:.3g} ({worst[1]})")
thr = pm.load_thresholds()
viol = [f for f in pm.judge(new, thr, cfg) if f.level == "violation"]
print(f"judged against {pm.THRESHOLDS_PATH.name} (sha256 {thr['sha256'][:12]}...): {len(viol)} violations")
