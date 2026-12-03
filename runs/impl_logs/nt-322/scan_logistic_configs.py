"""NT-322 criterion 1: every config and scenario in the repo that reaches DIRECTION_SKIP_INIT 'logistic'.

Scans the YAML files under configs/, runs/ and tests/fixtures/ (light files tracked in git; untracked run
directories on this machine included). A scenario spec (has ``schema_version``) is expanded into every cell and
validated (``Scenario.validate``); any other mapping whose keys are mostly Config fields is read as a stored config
(``Config.from_stored_dict``: the STORED_CONFIG_FILL rows for absent keys, then validate). For each it records
whether the effective config has the skip on with 'logistic' and DIRECTION_DEEP_ZERO_INIT off (the combination
NT-322 refuses), and whether it validates. Run it on the base commit and after the change, then diff.

    PYTHONPATH=<worktree>/src python runs/impl_logs/nt-322/scan_logistic_configs.py <repo root> > out.txt
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from neural_trade.core.config import STORED_CONFIG_FILL, Config
from neural_trade.experiments.scenario import Scenario

ROOT = Path(sys.argv[1]).resolve()
FIELDS = set(Config.field_names())


def combo(d) -> tuple:
    init = str(d.get("DIRECTION_SKIP_INIT", STORED_CONFIG_FILL["DIRECTION_SKIP_INIT"])).lower()
    skip = bool(d.get("DIRECTION_SKIP", True))
    deep = bool(d.get("DIRECTION_DEEP_ZERO_INIT", STORED_CONFIG_FILL["DIRECTION_DEEP_ZERO_INIT"]))
    return init, skip, deep


def main():
    files = []
    for sub in ("configs", "runs", "tests/fixtures"):
        files += sorted((ROOT / sub).rglob("*.yaml")) + sorted((ROOT / sub).rglob("*.yml"))
    n_scen = n_cfg = n_logistic = n_bad_combo = 0
    errors = []
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - not YAML we care about
            continue
        if not isinstance(data, dict):
            continue
        if "schema_version" in data and "variants" in data or ("schema_version" in data and "name" in data
                                                               and "folds" in data):
            n_scen += 1
            try:
                pairs = Scenario.from_yaml(p).validate()
            except Exception as exc:  # noqa: BLE001
                errors.append((rel, "scenario", f"{type(exc).__name__}: {str(exc)[:300]}"))
                continue
            seen = set()
            for cell, cfg in pairs:
                key = cell.configuration.name
                if key in seen:
                    continue
                seen.add(key)
                init, skip, deep = cfg.DIRECTION_SKIP_INIT.lower(), cfg.DIRECTION_SKIP, cfg.DIRECTION_DEEP_ZERO_INIT
                if skip and init == "logistic":
                    n_logistic += 1
                    print(f"LOGISTIC scenario {rel} :: {key} deep_zero={deep}")
                    if not deep:
                        n_bad_combo += 1
                        print(f"BADCOMBO scenario {rel} :: {key}")
            continue
        keys = set(data)
        if len(keys & FIELDS) < max(5, 0.8 * len(keys)):
            continue
        n_cfg += 1
        init, skip, deep = combo(data)
        if skip and init == "logistic":
            n_logistic += 1
            print(f"LOGISTIC config {rel} deep_zero={deep}")
            if not deep:
                n_bad_combo += 1
                print(f"BADCOMBO config {rel}")
        try:
            Config.from_stored_dict({k: v for k, v in data.items()}, strict=False)
        except Exception as exc:  # noqa: BLE001
            errors.append((rel, "config", f"{type(exc).__name__}: {str(exc)[:300]}"))
    for rel, kind, msg in errors:
        print(f"ERROR {kind} {rel} :: {msg}")
    print(json.dumps({"scenarios": n_scen, "configs": n_cfg, "logistic": n_logistic,
                      "logistic_without_deep_zero": n_bad_combo, "errors": len(errors)}))


if __name__ == "__main__":
    main()
