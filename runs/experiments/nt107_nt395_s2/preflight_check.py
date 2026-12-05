"""nt107_nt395_s2: the training preflight's census and maths for each arm, on the CPU, before any GPU time.

The same call the trainer's gate makes (preflight.gate -> run_census(Config.from_dict(requested), calibrated=True)) on
one cell per configuration of configs/scenarios/nt107_nt395_s2.yaml (fold -10, seed 0; neither is in the cache key).
It warms this worktree's preflight cache (runs/preflight_cache, git-ignored) and shows any finding before a GPU cell
would. Nothing is trained; nothing is bypassed: the real cells run the same gate under PREFLIGHT: block.

Run: CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 PYTHONPATH=<worktree>/src python preflight_check.py
Writes preflight_check.json next to this file.
"""
import json
import time
from pathlib import Path

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.experiments.scenario import Scenario
from neural_trade.training import preflight

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
spec = Scenario.from_yaml(WT / "configs/scenarios/nt107_nt395_s2.yaml")
out = {}
for cell, cfg in spec.validate():
    if cell.fold != -10:
        continue
    t0 = time.time()
    requested = preflight.requested_of(cfg)
    res = preflight.run_census(Config.from_dict(requested), calibrated=True)
    findings = res.get("findings") or []
    maths = res.get("maths") or {}
    out[cell.configuration.name] = {
        "cell": cell.key, "wall_s": round(time.time() - t0, 1), "status": res.get("status"),
        "cached_parts": res.get("cached_parts"), "n_findings": len(findings), "findings": findings,
        "warnings": [f for f in (res.get("warnings") or [])],
        "maths_status": maths.get("status") if isinstance(maths, dict) else None,
        "key": res.get("key"), "exact_key": res.get("exact_key"), "maths_key": res.get("maths_key")}
    print(cell.configuration.name, json.dumps({k: v for k, v in out[cell.configuration.name].items()
                                               if k not in ("findings",)}, default=str))
    for f in findings:
        print("   FINDING", json.dumps(f, default=str)[:400])
json.dump(out, open(HERE / "preflight_check.json", "w", encoding="utf-8"), indent=1, default=str)
