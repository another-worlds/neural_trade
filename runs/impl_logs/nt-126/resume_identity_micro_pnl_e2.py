"""NT-126 follow-up (lead's question 3, finding 7): would a resume of micro_pnl_e2 today keep or retrain its 9
stored cells? Reads only: the stored spec, the cells' config.yaml and meta.json. No TensorFlow (run with
NT_BLOCK_TF=1), no data, nothing written.

The runner (experiments/runner.py ``_mark_states``) counts a cell as done when a finished run has the same cell key,
the same ``settings_hash`` and the same config identity (``scenario.config_identity``: the Config values that differ
from today's class defaults, recomputed from the run's own config.yaml with ``Config.from_stored_yaml``). The code
commit is recorded (meta.json ``commit``) and never compared.

Usage: python resume_identity_micro_pnl_e2.py <checkout root>
"""
import json
import sys
from pathlib import Path

from neural_trade.core.config import Config
from neural_trade.experiments.scenario import Scenario, config_hash, config_identity

root = Path(sys.argv[1])
scen_dir = root / "runs" / "scenarios" / "micro_pnl_e2"
spec = json.loads((scen_dir / "specs" / "7e5a3c6ba127.json").read_text(encoding="utf-8"))
sc = Scenario.from_dict(spec, base_dir=root / "configs" / "scenarios")
print(f"spec_hash today {sc.spec_hash} (stored 7e5a3c6ba127); settings_hash today {sc.settings_hash}")

runs = sorted(p for p in scen_dir.iterdir() if p.is_dir() and p.name != "specs")
n_match = 0
diff_keys = {}
for cell, cfg in sc.validate():
    fresh = config_identity(cfg)
    mine = [p for p in runs if p.name.endswith("-" + cell.key) or p.name.split("-", 3)[-1] == cell.key]
    for p in mine:
        meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
        eng = meta.get("engine") or meta
        stored_cfg = Config.from_stored_yaml(p / "config.yaml")
        stored = config_identity(stored_cfg)
        same = config_hash(stored_cfg) == config_hash(cfg)
        same_settings = eng.get("settings_hash") == sc.settings_hash
        n_match += int(same and same_settings)
        keys = sorted(k for k in set(fresh) | set(stored) if fresh.get(k, "<default>") != stored.get(k, "<default>"))
        for k in keys:
            diff_keys.setdefault(k, (stored.get(k, "<default>"), fresh.get(k, "<default>")))
        print(f"{cell.key}: run {p.name}: identity {'MATCH' if same else 'differs'} "
              f"({config_hash(stored_cfg)} stored vs {config_hash(cfg)} today), settings "
              f"{'match' if same_settings else 'differ'} ({eng.get('settings_hash')}), commit {eng.get('commit')}, "
              f"{len(keys)} identity fields differ")
print(f"cells a resume would count as done: {n_match} of 9")
print("identity fields that differ (stored value -> value a cell planned today gets):")
for k, (a, b) in sorted(diff_keys.items()):
    print(f"  {k}: {a!r} -> {b!r}")
