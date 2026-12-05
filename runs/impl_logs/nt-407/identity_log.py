"""NT-407 criterion 5, reported: the LR-band identity of today's default under the new rule, and whether v2's identity
0c2119911b2b35b9 is reproduced. Also the identity of v2's measured run configs under the new rule.

    PYTHONPATH=<checkout>/src python identity_log.py <checkout>
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

from neural_trade.core.config import Config
from neural_trade.training import preflight as pf

WT = Path(sys.argv[1])
V2 = "0c2119911b2b35b9"
specs = Config.field_specs()
print("git rev-parse HEAD:", subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True,
                                            text=True).stdout.strip())
print("LR_BAND_OLD_VALUES:", pf.LR_BAND_OLD_VALUES)


def base_rule(values, drop=()):
    """The identity rule before NT-407 (every field but the paths group and LR_BAND_EXCLUDED), minus ``drop``."""
    kept = {k: v for k, v in values.items() if k in specs and specs[k].group != "paths"
            and k not in pf.LR_BAND_EXCLUDED and k not in drop}
    return hashlib.sha256(json.dumps(kept, sort_keys=True, default=str).encode()).hexdigest()[:16]


default = Config.from_yaml(WT / "configs/default.yaml")
vals = default.to_dict()
new = pf.lr_band_identity(default)
print(f"configs/default.yaml, the rule before NT-407:                    {base_rule(vals)}")
print(f"configs/default.yaml, before NT-407 minus INDICATOR_RATIO_FLOOR:  {base_rule(vals, ('INDICATOR_RATIO_FLOOR',))}"
      f"  ({'= v2' if base_rule(vals, ('INDICATOR_RATIO_FLOOR',)) == V2 else '!= v2'})")
print(f"configs/default.yaml, the NT-407 rule:                            {new}  "
      f"({'= v2' if new == V2 else '!= v2 ' + V2 + ': v2 hashed WINDOW_NORMALIZER: window_relative, now left out'})")
print(f"Config() under the NT-407 rule equals configs/default.yaml: {pf.lr_band_identity(Config()) == new}")
print(f"the NT-407 rule = the rule before minus both table fields: "
      f"{new == base_rule(vals, tuple(pf.LR_BAND_OLD_VALUES))}")
for change in ({"INDICATOR_RATIO_FLOOR": 1e-4}, {"WINDOW_NORMALIZER": "window_sigma"},
               {"WINDOW_NORMALIZER": "per_lag_standard"}):
    print(f"  {change} -> {pf.lr_band_identity(default.copy(**change))}")
runs = sorted((WT / "runs/experiments/lr_range_v2/runs").iterdir())
print(f"lr_range_v2's {len(runs)} measured runs (identity recorded / their config.yaml under the NT-407 rule):")
for run in runs:
    recorded = json.loads((run / "lr_range.json").read_text(encoding="utf-8"))["identity"]
    stored = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    flat = {}
    for k, v in stored.items():
        if isinstance(v, dict) and k not in specs:
            flat.update(v)
        else:
            flat[k] = v
    print(f"  {run.name}: recorded {recorded}, NT-407 rule {pf.lr_band_identity(Config.from_stored_dict(flat))}, "
          f"fields its config.yaml lacks: {sorted(k for k in specs if k not in flat)}")
