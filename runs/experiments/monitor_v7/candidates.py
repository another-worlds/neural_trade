"""monitor_v7 (NT-382): the candidate cells, from census.json only (metadata; no detector value is read here).

Groups every run of the census by layout (v4's layouts), network (the hygiene bundle, D-073, or not), whether a monitor
study used it, and its scenario or study, and prints the unused healthy runs of the default network per layout and
study with their seeds, folds, fold starts, epoch budget, early stopping and the keys their network differs in from a
v4 calibration cell. Plain Python, no TensorFlow.

    python runs/experiments/monitor_v7/candidates.py [--census runs/experiments/monitor_v7/census.json]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--census", default=str(HERE / "census.json"))
    args = ap.parse_args()
    rows = json.loads(Path(args.census).read_text(encoding="utf-8"))
    print("runs:", len(rows))
    print("config errors:", sum(1 for r in rows if "config_error" in r))
    print("used by (counts):", dict(Counter(u for r in rows for u in r.get("used_by", []))))
    groups = defaultdict(list)
    for r in rows:
        if r.get("used_by") or "config_error" in r:
            continue
        groups[(r.get("layout_v4"), r.get("bundle"), r.get("store", "").split("/")[-2], r.get("scenario"))].append(r)
    print("\nunused runs by (layout, bundle, store, scenario):")
    for k in sorted(groups, key=str):
        g = groups[k]
        diffs = Counter(tuple(r.get("net_diff_vs_v4_cell") or ()) for r in g)
        print(f"- {k}: {len(g)} runs; healthy {sum(bool(r.get('healthy')) for r in g)}; injected "
              f"{sum(bool(r.get('injected')) for r in g)}; status {dict(Counter(r.get('result_status') for r in g))}")
        print(f"    folds {sorted(Counter(r.get('FOLD_INDEX') for r in g).items(), key=str)}; seeds "
              f"{sorted(Counter(r.get('SEED') for r in g).items(), key=str)}")
        print(f"    epochs {dict(Counter(r.get('EPOCHS') for r in g))}; logged {sorted(r.get('epochs_logged') for r in g)}")
        print(f"    EARLY {dict(Counter(r.get('EARLY') for r in g))}; early_stopping "
              f"{dict(Counter(r.get('early_stopping') for r in g))}; det GRU {dict(Counter(r.get('DETERMINISTIC_GRU') for r in g))}")
        print(f"    thresholds {dict(Counter(r.get('MONITOR_THRESHOLDS') for r in g))}; mode "
              f"{dict(Counter(r.get('MONITOR_MODE') for r in g))}; files {dict(Counter(tuple(r.get('files', [])) for r in g))}")
        print(f"    fold starts {sorted(Counter(str(r.get('fold_start')) for r in g).items())[:12]}")
        print(f"    csv {dict(Counter(str(r.get('CSV_PATH')).split('/')[-1] for r in g))}; train min "
              f"{dict(Counter(r.get('TRAIN_MINUTES') for r in g))}; stamps {min(r.get('stamp') or '' for r in g)}.."
              f"{max(r.get('stamp') or '' for r in g)}")
        for d, n in diffs.most_common(4):
            print(f"    net diff vs a v4 cell ({n}): {list(d)[:12]}{' ...' if len(d) > 12 else ''}")
        print(f"    e.g. {g[0]['rel']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
