"""NT-091 point 3: which stored runs and shipped specs set a DATA_END that the new rule (data.processor.apply_data_end)
refuses, and whether reading them still works. Read only: nothing is written outside --out.

Scans (under --root, the main checkout):
  * every run directory's config.yaml under runs/ (Config.from_stored_yaml: the stored-record path), DATA_END set;
  * every screen spec record runs/screens/*/spec-*.json and every result row's data_end;
  * every committed spec: configs/screens/**/*.yaml, configs/scenarios/**/*.yaml, configs/*.yaml (base + overrides,
    each slice / variant that sets DATA_END or DATA_END_PROTECTED_DAYS).
For each one with a DATA_END: the file's preprocessed bars are loaded once per file and apply_data_end is called
with a fresh Config (the new-run path: refused or allowed) and with the stored-record Config (must not raise).

  NT_BLOCK_TF=1 PYTHONPATH=<tree>/src python scan_refused.py --root <main checkout> --out scan.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import yaml

TREE = Path(__file__).resolve().parents[3]   # this worktree

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
ROOT = Path(args.root)
os.chdir(ROOT)

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.data.processor import DataProcessor, apply_data_end  # noqa: E402

frames = {}


def frame(cfg):
    key = (str(cfg.CSV_PATH), str(cfg.DATA_LOADER), tuple(cfg.PREPROCESSORS), int(cfg.RESAMPLE_MINUTES))
    if key not in frames:
        try:
            dp = DataProcessor(cfg)
            frames[key] = dp.preprocess(dp.load_raw())
        except Exception as exc:     # noqa: BLE001 - a missing file is reported, not fatal
            frames[key] = exc
    return frames[key]


def judge(cfg_new, cfg_stored=None):
    df = frame(cfg_new)
    if isinstance(df, Exception):
        return {"file": str(cfg_new.CSV_PATH), "error": f"{type(df).__name__}: {df}"}
    out = {"file": str(cfg_new.CSV_PATH), "DATA_END": cfg_new.DATA_END,
           "DATA_END_PROTECTED_DAYS": float(cfg_new.DATA_END_PROTECTED_DAYS)}
    try:
        apply_data_end(df, cfg_new)
        out["new_run"] = "allowed"
    except ValueError as exc:
        out["new_run"] = "refused: " + str(exc)
    if cfg_stored is not None:
        try:
            apply_data_end(df, cfg_stored)
            out["stored_read"] = "reads"
        except ValueError as exc:
            out["stored_read"] = "FAILS: " + str(exc)
    return out


report = {"git": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parent).stdout.strip(),
          "root": str(ROOT), "runs": [], "screens": [], "specs": []}

# stored run directories
n_cfg = 0
for path in sorted(Path("runs").rglob("config.yaml")):
    n_cfg += 1
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:            # noqa: BLE001
        continue
    if not isinstance(data, dict) or data.get("DATA_END") in (None, "null"):
        continue
    try:
        stored = Config.from_stored_yaml(path)
    except Exception as exc:     # noqa: BLE001
        report["runs"].append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
        continue
    fresh = Config.from_dict(stored.to_dict())
    report["runs"].append(dict(judge(fresh, stored), path=str(path)))
report["n_run_configs_scanned"] = n_cfg

# screen records and their rows' slices
for rec_path in sorted(Path("runs/screens").glob("*/spec-*.json")):
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    # every stored record names configs/default.yaml as its base (relative to its spec file's folder)
    # read with this tree's code, so this tree's default.yaml (the main checkout's may carry fields merged later)
    base = Config.from_yaml(TREE / "configs" / "default.yaml") if rec.get("base_config") else Config()
    ov = dict(rec.get("overrides") or {})
    ends = set(rec.get("slices") or [])
    for res in rec_path.parent.glob("results*.jsonl"):
        for line in res.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ends.add(json.loads(line).get("data_end"))
    for end in sorted(e for e in ends if e is not None):
        cfg = Config.from_dict(dict(base.to_dict(), **ov, DATA_END=end))
        report["screens"].append(dict(judge(cfg), record=str(rec_path)))

# committed specs
for spec_path in sorted(list(Path("configs/screens").rglob("*.yaml")) + list(Path("configs/scenarios").rglob("*.yaml"))
                        + list(Path("configs").glob("*.yaml"))):
    try:
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    except Exception:            # noqa: BLE001
        continue
    if not isinstance(spec, dict):
        continue
    texts = json.dumps(spec, default=str)
    if "DATA_END" not in texts and not spec.get("slices"):
        continue
    report["specs"].append({"path": str(spec_path), "mentions_DATA_END": True})
    ov = dict(spec.get("overrides") or {})
    base_rel = spec.get("base_config")
    try:
        base = Config.from_yaml((spec_path.parent / base_rel).resolve()) if base_rel else Config()
    except Exception:            # noqa: BLE001
        base = Config()
    for end in spec.get("slices") or ([ov["DATA_END"]] if ov.get("DATA_END") else []):
        if end is None:
            continue
        try:
            cfg = Config.from_dict(dict(base.to_dict(), **{k: v for k, v in ov.items() if k != "DATA_END"},
                                        DATA_END=end))
        except Exception as exc:  # noqa: BLE001
            report["specs"].append({"path": str(spec_path), "slice": end, "error": str(exc)})
            continue
        report["specs"].append(dict(judge(cfg), path=str(spec_path)))

refused = [r for k in ("runs", "screens", "specs") for r in report[k] if str(r.get("new_run", "")).startswith("refused")]
fails = [r for r in report["runs"] if str(r.get("stored_read", "")).startswith("FAILS")]
report["n_refused"] = len(refused)
report["n_stored_read_failures"] = len(fails)
Path(args.out).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
print(f"git {report['git']}  run configs scanned {n_cfg}, with DATA_END {len(report['runs'])}; screen slices "
      f"{len(report['screens'])}; spec entries {len(report['specs'])}")
print(f"refused for a new run: {len(refused)}; stored runs that no longer read: {len(fails)}")
for r in refused:
    print("  REFUSED", r.get("path") or r.get("record"), r.get("DATA_END"), r.get("DATA_END_PROTECTED_DAYS"),
          "|", r["new_run"][:200])
for k in ("runs", "screens", "specs"):
    for r in report[k]:
        if "error" in r:
            print("  ERROR", k, r.get("path") or r.get("record"), r["error"][:200])
