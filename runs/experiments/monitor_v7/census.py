"""monitor_v7 census (NT-382): every stored run with NT-037's health fields, with its metadata ONLY.

It reads config.yaml, the run id, result.json's status, the presence of the monitor's files and which calibration or
study used the run. It computes NO detector value and no alarm: the SPEC names the calibration and the held-out cells
from this table before any value of the new statistic is computed (D-064's order; NT-382's amendment).

"Used by" lists the monitor studies whose calibration or evaluation read the run's detector values:

* v1 (NT-327), v2 (NT-333), v3's reference layout (NT-357), v4 (NT-370's 42 cells), NT-370's 21 held-out cells,
  NT-356 (every cell of the scenarios ``monitor_v5_*``), NT-421 (every cell of ``monitor_v6_*``), NT-357's
  full-block overfit runs;
* a study that only reported its own alarms in passing is not a calibration; the SPEC says what is known about those.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/experiments/monitor_v7/census.py \\
        --out runs/experiments/monitor_v7/census.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
sys.path.insert(0, str(WORKTREE / "scripts"))
sys.path.insert(0, str(WORKTREE / "runs" / "experiments" / "monitor_oos_v1"))

import neural_trade  # noqa: E402,F401  (puts the CUDA DLLs on PATH before TensorFlow)
import calibrate_monitor as cm  # noqa: E402
import yaml  # noqa: E402
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.training.monitor import load_thresholds, match_layout  # noqa: E402

MAIN = Path("D:/Разобрать/nt/neural_trade")
NT = MAIN.parent
#: the run stores scanned: the main checkout first (a run found twice keeps its first copy), then every experimenter
#: worktree, NT-357's worktree and the second session's worktree of tonight
STORES = ([MAIN / "runs"] + sorted(p / "runs" for p in NT.glob("nt_exp_*") if (p / "runs").is_dir())
          + [p / "runs" for p in (NT / "nt_357", NT / "nt_hyp_night") if (p / "runs").is_dir()])
BUNDLE = {"DIRECTION_SKIP_INIT": "logistic", "DIRECTION_SKIP_STANDARDIZE": True, "DIRECTION_DEEP_ZERO_INIT": True,
          "VARIANCE_CONTEXT": True, "TRUNK_INPUT_NORM": "standardize", "LAMBDA_EXTENDED_TREND": 0.0}
KEYS = ("FOLD_INDEX", "SEED", "EPOCHS", "EARLY", "PATIENCE", "LR", "INDICATOR_LR_MULT", "MONITOR_MODE",
        "MONITOR_THRESHOLDS", "PROBE_GRADIENTS", "DETERMINISTIC_GRU", "WINDOW_NORMALIZER", "BATCH_SIZE",
        "TRAIN_MINUTES", "CSV_PATH")
#: config keys that do not make another network: the fold, the seed, paths, the monitor, the probe, the GRU kernel's
#: determinism, the epoch budget and the early-stopping patience (both recorded separately)
NOT_NETWORK = {"FOLD_INDEX", "SEED", "MODEL_PATH", "SCALER_PATH", "ARTIFACTS_DIR", "CSV_PATH", "MONITOR_MODE",
               "MONITOR_THRESHOLDS", "PROBE_GRADIENTS", "PROBE_EVERY", "DETERMINISTIC_GRU", "EPOCHS", "EARLY",
               "PATIENCE", "PREFLIGHT", "RUN_NAME", "RUNS_DIR", "LOG_DIR", "PLUGINS_DIR", "TRAIN_METRICS_EVERY"}
RUN_ID = re.compile(r"^(\d{8}T\d{6}Z)-([0-9a-f]{7,8})(-dirty)?-")


def _names(paths):
    return {str(p).replace("\\", "/").rstrip("/").split("/")[-1] for p in paths}


def used_lists():
    """Run directory names by the monitor study that read their detector values."""
    import oos_lib as L

    v1 = _names(r["run"] for r in json.loads(
        (MAIN / "runs/impl_logs/nt-327/calibration/calibration_run_statistics.json").read_text(encoding="utf-8")))
    v2 = set(json.loads((MAIN / "runs/experiments/monitor_v2/calibration/healthy.json").read_text(
        encoding="utf-8"))["healthy"])
    v3_ref = _names(json.loads(
        (MAIN / "runs/impl_logs/nt-357/calibration/reference_runs.json").read_text(encoding="utf-8"))["runs"])
    v4 = _names(L.CALIBRATION)
    nt370_ho = {r["run_id"] for r in json.loads(
        (MAIN / "runs/experiments/monitor_oos_v1/oos/held_out_cells.json").read_text(encoding="utf-8"))}
    return {"v1_calibration": v1, "v2_calibration": v2, "v3_reference_calibration": v3_ref,
            "v4_calibration": v4, "nt370_held_out": nt370_ho}


def scenario_of(rel: str) -> str:
    parts = rel.split("/")
    if parts[0] == "scenarios" and len(parts) > 2:
        return parts[1]
    if parts[0] == "experiments" and len(parts) > 2:
        return parts[1]
    return parts[0] if len(parts) > 1 else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    v4 = load_thresholds(WORKTREE / "configs" / "monitor_thresholds_v4.yaml")
    used = used_lists()
    import oos_lib as L
    ref_cfg = yaml.safe_load((MAIN / "runs" / L.CALIBRATION[0] / "config.yaml").read_text(encoding="utf-8")) or {}
    seen, rows = set(), []
    for store in STORES:
        for path in sorted(store.rglob("metrics.jsonl")):
            d = path.parent
            rid = d.name
            if rid in seen or not (d / "config.yaml").is_file():
                continue
            rows_m = cm.read_rows(path)
            if not rows_m or "grad_norm_max_main" not in rows_m[0]:
                continue                       # no NT-037 health fields: never calibrated, never replayed
            seen.add(rid)
            rel = str(d.relative_to(store)).replace("\\", "/")
            rec = {"run_id": rid, "store": str(store).replace("\\", "/"), "rel": rel, "scenario": scenario_of(rel),
                   "healthy": cm.is_healthy(rows_m), "epochs_logged": len(rows_m),
                   "injected": "inject" in rel.lower() or "stress" in rel.lower(),
                   "files": sorted(p.name for p in d.iterdir() if p.name in (
                       "monitor.json", "probe.jsonl", "steps.jsonl", "alarms.jsonl", "result.json", "status.json"))}
            try:
                rec["result_status"] = json.loads((d / "result.json").read_text(encoding="utf-8")).get("status")
            except (OSError, ValueError):
                rec["result_status"] = None
            m = RUN_ID.match(rid)
            rec["stamp"], rec["code"] = (m.group(1), m.group(2)) if m else (None, None)
            u = sorted(k for k, s in used.items() if rid in s)
            if rec["scenario"].startswith("monitor_v5_"):
                u.append("nt356_v5_cells")
            if rec["scenario"].startswith("monitor_v6_"):
                u.append("nt421_v6_cells")
            if "nt357" in rel or store.parent.name == "nt_357":
                u.append("nt357_overfit_or_calibration")
            rec["used_by"] = sorted(set(u))
            try:
                cfg = Config.from_stored_yaml(d / "config.yaml")
                raw = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {}
            except Exception as exc:          # noqa: BLE001
                rec["config_error"] = type(exc).__name__
                rows.append(rec)
                continue
            rec["layout_v4"] = match_layout(v4.layouts, cfg)
            rec["bundle"] = all(getattr(cfg, k, None) == v for k, v in BUNDLE.items())
            rec["population"] = cm.population_of(d)
            for k in KEYS:
                v = getattr(cfg, k, None)
                rec[k] = v if isinstance(v, (int, float, str, bool, type(None))) else str(v)
            rec["early_stopping"] = "early_stopping" in list(getattr(cfg, "CALLBACKS", []) or [])
            fs = getattr(cfg, "FOLD_STARTS", None)
            rec["fold_start"] = (fs[cfg.FOLD_INDEX] if fs and isinstance(cfg.FOLD_INDEX, int)
                                 and -len(fs) <= cfg.FOLD_INDEX < len(fs) else None)
            rec["net_diff_vs_v4_cell"] = sorted(k for k in set(raw) | set(ref_cfg) if k not in NOT_NETWORK
                                                and raw.get(k) != ref_cfg.get(k))
            rows.append(rec)
    Path(args.out).write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    print("runs with health fields:", len(rows), "| stores:", len(STORES))
    by = Counter((r.get("layout_v4"), r.get("bundle"), bool(r.get("used_by")), r.get("healthy")) for r in rows)
    for k, n in sorted(by.items(), key=lambda kv: str(kv[0])):
        print(f"  layout {k[0]!s:14} bundle {k[1]!s:5} used {k[2]!s:5} healthy {k[3]!s:5}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
