"""NT-326 repair round 1, evidence: the v1 share bounds block a healthy configuration whose initialisation draw is new.

Runs the branch's v1 code (``preflight_maths.measure``, gradient census on the ``training=False`` forward) on
``configs/default.yaml`` at N = 3 under several census seeds (the model's initial weights, the synthetic batch and the
noise draws all follow ``preflight.CENSUS_SEED``), and on the default at N = 2, 4 and 5 under the census's own seed,
and judges each against ``configs/preflight_thresholds_v1.yaml``. Prints one line per case with its violations.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/impl_logs/nt-326/round1/v1_draws.py <worktree> <out.json>
"""
import json
import sys
from pathlib import Path

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.registries import load_all
from neural_trade.training import preflight as pf
from neural_trade.training import preflight_maths as pm

WT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
thr = pm.load_thresholds(WT / "configs" / "preflight_thresholds_v1.yaml")
base = Config.from_yaml(WT / "configs" / "default.yaml")
seed0 = pf.CENSUS_SEED
cases = [(f"N3 seed {seed0 + 7919 * s}", base, seed0 + 7919 * s) for s in range(8)]
for hz in ([10, 20], [10, 15, 20, 30], [10, 15, 20, 30, 40]):
    cases.append((f"N{len(hz)} seed {seed0}", base.copy(HORIZON_STEPS=hz, EXTENDED_TREND_PERIODS=hz), seed0))
out = []
print(f"thresholds v1 sha256 {thr['sha256']}")
for label, cfg, seed in cases:
    pf.CENSUS_SEED = seed
    load_all(cfg, strict=False)
    meas = pm.measure(cfg, steps=0, parts=("terms", "gradient"))
    viol = [f for f in pm.judge(meas, thr, cfg) if f.level == "violation"]
    out.append({"case": label, "violations": [f.message for f in viol]})
    print(f"{label}: {len(viol)} violation(s)" + "".join(f"\n    {f.kind} {f.field}: {f.message[:150]}" for f in viol),
          flush=True)
OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
