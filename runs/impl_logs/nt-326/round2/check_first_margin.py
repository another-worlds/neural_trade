"""NT-326 repair round 2: the over-weighted terms against the first v4 derivation (one upper margin for all terms) and
the second (one per term), before the file is committed: the evidence for the rule change in 'gradient_share'.

The reference default under the census seed (k = 0), measured as the preflight measures (spec 3, calibrated), with
LAMBDA_T_PERP x100 (qa-deep's mutation of round 1), LAMBDA_CASIMIR x1000 and LAMBDA_VAC_OVERFLOW x1000 (the lead's);
each judged against both derivations.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python check_first_margin.py <worktree> <calibration dir>
"""
import json
import sys
from pathlib import Path

import neural_trade  # noqa: F401
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.registries import load_all
from neural_trade.training import preflight_maths as pm

WT, CAL = Path(sys.argv[1]), Path(sys.argv[2])
first = json.loads((CAL / "first_derivation_one_margin" / "thresholds_derived.json").read_text(encoding="utf-8"))
second = json.loads((CAL / "thresholds_derived.json").read_text(encoding="utf-8"))
default = Config.from_yaml(WT / "configs" / "default.yaml")
for field, mult in (("LAMBDA_T_PERP", 100.0), ("LAMBDA_CASIMIR", 1000.0), ("LAMBDA_VAC_OVERFLOW", 1000.0)):
    cfg = default.copy(**{field: getattr(default, field) * mult})
    load_all(cfg, strict=False)
    meas = pm.measure(cfg, steps=0, parts=("terms", "units", "gradient"))
    for name, d in (("one upper margin for all terms", first), ("one upper margin per term", second)):
        viol = [f for f in pm.judge(json.loads(json.dumps(meas)), d["thresholds"], cfg) if f.level == "violation"]
        print(f"{field} x{mult:g} against {name}: {len(viol)} violations "
              + "; ".join(f"{f.kind} {f.field} {f.detail.get('group', '')} {f.detail.get('share', '')}"
                          f" {f.detail.get('bounds', '')}" for f in viol), flush=True)
    tf.keras.backend.clear_session()
