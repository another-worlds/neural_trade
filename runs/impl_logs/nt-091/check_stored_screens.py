"""NT-093 (2), read only: how many of the stored screen rows (runs/screens/*/results*.jsonl of the main checkout) a
resume of today's spec recognises as finished.

For each stored screen: this tree's committed spec (configs/screens/campaign_l1/<block>.yaml, configs/screens/<name>.yaml)
is built (``build_trials``: today's trial keys), and each stored row is counted when
  (a) its recorded ``trial_key`` is one of today's keys (the rule before NT-093),
  (b) the identity recomputed from the configuration it records is (``experiments.screen._finished_keys``),
plus whether the directory's spec record has the spec's base config and overrides (the condition of (b)), and whether
a resume of the directory is allowed at all (``_check_recorded_variance_context``: records written before NT-323 are
refused, NT-360). Nothing is written to the store: the directories are read in place.

  PYTHONPATH=<tree>/src CUDA_VISIBLE_DEVICES=-1 python check_stored_screens.py --root <main checkout>
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--fake-tf", action="store_true", help="a stand-in for TensorFlow (nothing trains)")
args = ap.parse_args()
ROOT = Path(args.root)
HERE = Path(__file__).resolve().parent
os.chdir(ROOT)                                    # the specs name Bitcoin_BTCUSDT.csv relative to the checkout

if "--fake-tf" in os.sys.argv or os.environ.get("NT091_FAKE_TF"):
    # No TensorFlow is needed for what is checked here (spec, trials, identities, files); the memory gate refused a
    # TensorFlow start, so a stand-in module satisfies screen.py's module-level ``tf.`` references. Nothing trains.
    import sys
    import types

    class _Fake(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            value = type(name, (), {}) if name[:1].isupper() else _Fake(f"{self.__name__}.{name}")
            setattr(self, name, value)
            return value

        def __call__(self, *a, **k):
            return a[0] if len(a) == 1 and callable(a[0]) and not k else (lambda f: f)

    sys.modules["tensorflow"] = _Fake("tensorflow")
import neural_trade  # noqa: E402,F401
from neural_trade.experiments.screen import (ScreenError, ScreenSpec, _check_recorded_variance_context,  # noqa: E402
                                             _finished_keys, _read_jsonl, _result_paths, build_trials)

SPECS = {"l1_A_hyper": "configs/screens/campaign_l1/A_hyper.yaml",
         "l1_B_loss_weights": "configs/screens/campaign_l1/B_loss_weights.yaml",
         "l1_C_physics": "configs/screens/campaign_l1/C_physics.yaml",
         "l1_D_loss_choice": "configs/screens/campaign_l1/D_loss_choice.yaml",
         "l1_E_maths": "configs/screens/campaign_l1/E_maths.yaml",
         "example_6h": "configs/screens/example_6h.yaml"}
head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
print(f"git {head} (the code); store {ROOT / 'runs' / 'screens'} (read only)")
tot = {"rows": 0, "a": 0, "b": 0}
for name, spec_path in SPECS.items():
    out_dir = ROOT / "runs" / "screens" / name
    if not out_dir.is_dir():
        continue
    spec = ScreenSpec.from_yaml(HERE.parents[2] / spec_path)   # this tree's spec and default.yaml (its code reads them)
    rows = [r for p in _result_paths(out_dir) for r in _read_jsonl(p)]
    today = {t.key for t in build_trials(spec)}
    recorded = {r.get("trial_key") for r in rows}
    a = sum(1 for r in rows if r.get("trial_key") in today)
    found = _finished_keys(out_dir, spec)
    import json as _json
    records = [_json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("spec-*.json"))]
    def part(r):
        return (r.get("base_config"), r.get("overrides") or {}, (r.get("run") or {}).get("epochs"))
    same_part = all(part(rec) == part(spec.to_dict()) for rec in records)
    # (b) per row: is the identity recomputed from this row one of today's keys?
    from neural_trade.experiments.screen import _row_identity
    base = spec.base()
    b = sum(1 for r in rows if same_part and _row_identity(r, base) in today)
    try:
        _check_recorded_variance_context(spec, out_dir, bool(base.VARIANCE_CONTEXT))
        resume = "allowed"
    except ScreenError as exc:
        resume = "refused (" + str(exc).split(":")[2].strip()[:60] + "...)"
    print(f"{name}: {len(rows)} rows, today's spec {len(today)} trials; record matches the spec's base and overrides: "
          f"{same_part}; (a) recorded key is today's: {a}; (b) recomputed identity would be today's if their base were (not provable from the record): {b}; today's trials a "
          f"resume would skip: {len(today & found)} of {len(today)}; recorded keys {len(recorded)}; resume: {resume}")
    if name.startswith("l1_"):
        tot["rows"] += len(rows)
        tot["a"] += a
        tot["b"] += b
print(f"campaign l1: {tot['rows']} rows; (a) {tot['a']} match by recorded key; (b) {tot['b']} by recomputed identity")
