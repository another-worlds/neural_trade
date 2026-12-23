"""NT-193: record what every committed scenario's cells are, before and after the purge-gap change.

For each ``configs/scenarios/*.yaml``: the spec and settings hashes, and per configuration the config hash, the input
reach parts (LOOKBACK, the longest EXTENDED_TREND_PERIODS lag, max(HORIZON_STEPS)) and, when its data file can be read,
the fold layout (each fold's gap and its four blocks' first and last decision-bar timestamps and sizes).

    python record_layouts.py OUT.json [--data repo|local]

``--data repo`` (the test fixture): only data files tracked in git (the 30-day Binance file), so CI can recompute it.
``--data local``: also every data file present on this machine (the forward file, the long file).
Run with PYTHONPATH=<checkout>/src and CUDA_VISIBLE_DEVICES=-1; needs no TensorFlow.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def tracked_files():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    return {(ROOT / p).resolve() for p in out.stdout.splitlines()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--data", choices=("repo", "local"), default="repo")
    ap.add_argument("--skip-long", action="store_true", help="leave out Bitcoin_BTCUSDT.csv (290 MB)")
    args = ap.parse_args(argv)

    sys.path.insert(0, str(ROOT / "src"))
    import os
    os.chdir(ROOT)              # relative CSV_PATHs resolve against the checkout, as the engine runs them
    from neural_trade.core.exceptions import InvalidConfigurationError
    from neural_trade.data.loaders import resolve_data_path
    from neural_trade.experiments.dataset import LayoutCache
    from neural_trade.experiments.scenario import Scenario, config_hash

    tracked = tracked_files()
    cache = LayoutCache()
    record = {}
    t0 = time.time()
    for path in sorted((ROOT / "configs" / "scenarios").glob("*.yaml")):
        sc = Scenario.from_yaml(path)
        entry = {"spec_hash": sc.spec_hash, "settings_hash": sc.settings_hash, "configurations": {}}
        for conf in sc.configurations():
            cfg = conf.config
            item = {"config_hash": config_hash(cfg), "LOOKBACK": int(cfg.LOOKBACK),
                    "max_period": int(max(cfg.EXTENDED_TREND_PERIODS)), "max_horizon": int(max(cfg.HORIZON_STEPS)),
                    "WINDOW_STEP": int(cfg.WINDOW_STEP), "FOLD_LAYOUT": str(cfg.FOLD_LAYOUT),
                    "CSV_PATH": str(cfg.CSV_PATH)}
            data = resolve_data_path(cfg.CSV_PATH)
            readable = data.is_file() and (data.resolve() in tracked or args.data == "local")
            if readable and args.skip_long and data.name == "Bitcoin_BTCUSDT.csv":
                readable = False
            if readable:
                try:
                    layout = cache.get(cfg)
                    item["n_sequences"] = int(layout.n_sequences)
                    item["folds"] = [{"gap": f["gap"], "blocks": {k: [b["first_timestamp"], b["last_timestamp"], b["n"]]
                                                                  for k, b in f["blocks"].items()}}
                                     for f in layout.folds]
                except InvalidConfigurationError as exc:
                    item["layout_error"] = str(exc)
            entry["configurations"][conf.name] = item
        record[path.name] = entry
        print(f"{path.name}: {len(entry['configurations'])} configurations, {time.time() - t0:.0f} s", flush=True)
    Path(args.out).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
