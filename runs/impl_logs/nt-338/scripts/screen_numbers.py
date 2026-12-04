"""NT-338 criterion 7 for the screen path: the first 4 trials of configs/screens/example_6h.yaml (one structural group:
a fresh-graph trial, then three reused ones) on the tree under test (PYTHONPATH), CPU, with the real census and a fresh
cache. Writes every row (health, direction AUC, timings, preflight) to <out.json>. Compare two such files with
--compare a.json b.json: every health number and AUC must be equal, bit for bit.
Usage: python screen_numbers.py run <tag> <checkout> <out.json> | python screen_numbers.py compare <a.json> <b.json>
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

if sys.argv[1] == "compare":
    a = {r["trial_key"]: r for r in json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))}
    b = {r["trial_key"]: r for r in json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))}
    assert set(a) == set(b), (sorted(a), sorted(b))
    bad = 0
    for key in sorted(a, key=lambda k: a[k]["trial_index"]):
        ra, rb = a[key], b[key]
        same_h = ra["health"] == rb["health"]
        same_a = ra["direction_auc"] == rb["direction_auc"]
        bad += (not same_h) + (not same_a)
        print(f"trial {ra['trial_index']:2d} {ra['config_diff']} seed {ra['seed']} slice {ra['data_end']}: "
              f"health equal {same_h}, direction AUC equal {same_a}; final_train_loss {ra['health'].get('final_train_loss')!r} "
              f"vs {rb['health'].get('final_train_loss')!r}; passed {ra['passed']} vs {rb['passed']}")
    print("ALL EQUAL" if bad == 0 else f"{bad} DIFFERENCES")
    raise SystemExit(1 if bad else 0)

_, _, tag, checkout, out = sys.argv
checkout = Path(checkout)
scratch = Path(__file__).resolve().parent
cache = scratch / f"screen_cache_{tag}"
store = scratch / f"screen_store_{tag}"
for p in (cache, store):
    if p.exists():
        shutil.rmtree(p)
os.environ["NT_PREFLIGHT_CACHE"] = str(cache)
os.environ.pop("NT_PREFLIGHT_CENSUS", None)
os.chdir(checkout)

import neural_trade  # noqa: E402,F401
from neural_trade.experiments.screen import ScreenSpec, merge_results, run_screen  # noqa: E402

spec = ScreenSpec.from_yaml(checkout / "configs" / "screens" / "example_6h.yaml")
t0 = time.perf_counter()
report = run_screen(spec, store=str(store), max_trials=4)
print(f"[{tag}] {neural_trade.__file__}: {report.to_dict()} in {time.perf_counter() - t0:.1f} s")
rows = sorted(merge_results(store=str(store), name=spec.name), key=lambda r: r["trial_index"])
for r in rows:
    pf = r.get("preflight") or {}
    print(f"[{tag}] trial {r['trial_index']} {r['config_diff']} seed {r['seed']}: passed {r['passed']} wall "
          f"{r['wall_s']:.1f} s train_s {r['timings'].get('train_s', float('nan')):.1f} s; preflight passed "
          f"{pf.get('passed')} census {pf.get('census')} seconds {pf.get('seconds')}")
Path(out).write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
