"""monitor_oos_v1 census (NT-370): every stored run that carries NT-037's health fields, with its metadata ONLY.

It reads config.yaml, the run id, the presence of the monitor's files and which calibration used the run. It computes
NO detector value and no alarm: the SPEC names the calibration and held-out cells from this table before any
out-of-sample rate is computed (D-064's order).

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/experiments/monitor_oos_v1/census.py \
        --out runs/experiments/monitor_oos_v1/census.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
sys.path.insert(0, str(WORKTREE / "scripts"))

import neural_trade  # noqa: E402,F401  (puts the CUDA DLLs on PATH before TensorFlow)
import calibrate_monitor as cm  # noqa: E402
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.training.monitor import load_thresholds, match_layout  # noqa: E402

MAIN = Path("D:/Разобрать/nt/neural_trade")
NT = MAIN.parent
#: the run stores scanned: the main checkout first (a run found twice keeps its main-checkout copy)
STORES = [MAIN / "runs"] + sorted(p / "runs" for p in NT.glob("nt_exp_*") if (p / "runs").is_dir()) + [
    NT / "nt_357" / "runs"]
BUNDLE = {"DIRECTION_SKIP_INIT": "logistic", "DIRECTION_SKIP_STANDARDIZE": True, "DIRECTION_DEEP_ZERO_INIT": True,
          "VARIANCE_CONTEXT": True, "TRUNK_INPUT_NORM": "standardize", "LAMBDA_EXTENDED_TREND": 0.0}
KEYS = ("FOLD_INDEX", "SEED", "EPOCHS", "EARLY", "PATIENCE", "LR", "MONITOR_MODE", "MONITOR_THRESHOLDS",
        "PROBE_GRADIENTS", "DETERMINISTIC_GRU", "WINDOW_NORMALIZER", "MAX_SEQUENCE_COUNT", "BATCH_SIZE")
RUN_ID = re.compile(r"^(\d{8}T\d{6}Z)-([0-9a-f]{7,8})(-dirty)?-")


def used_lists():
    v1 = {r["run"].split("/")[-1] for r in json.loads(
        (MAIN / "runs/impl_logs/nt-327/calibration/calibration_run_statistics.json").read_text(encoding="utf-8"))}
    v2 = set(json.loads((MAIN / "runs/experiments/monitor_v2/calibration/healthy.json").read_text(
        encoding="utf-8"))["healthy"])
    v3_ref = {r.split("/")[-1] for r in json.loads(
        (MAIN / "runs/impl_logs/nt-357/calibration/reference_runs.json").read_text(encoding="utf-8"))["runs"]}
    return {"v1": v1, "v2": v2, "v3_reference": v3_ref, "v3_binance_timed": v2}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    v3 = load_thresholds("v3")
    used = used_lists()
    seen, rows = set(), []
    for store in STORES:
        for path in sorted(store.rglob("metrics.jsonl")):
            d = path.parent
            rid = d.name
            if rid in seen:
                continue
            rows_m = cm.read_rows(path)
            if not rows_m or "grad_norm_max_main" not in rows_m[0]:
                continue                       # no NT-037 health fields: never calibrated, never replayed
            seen.add(rid)
            rec = {"run_id": rid, "store": str(store).replace("\\", "/"),
                   "rel": str(d.relative_to(store)).replace("\\", "/"),
                   "healthy": cm.is_healthy(rows_m), "epochs_logged": len(rows_m),
                   "injected": "inject" in str(d).lower(),
                   "files": sorted(p.name for p in d.iterdir() if p.name in (
                       "monitor.json", "probe.jsonl", "steps.jsonl", "alarms.jsonl", "result.json", "status.json"))}
            m = RUN_ID.match(rid)
            rec["stamp"], rec["code"], rec["dirty"] = (m.group(1), m.group(2), bool(m.group(3))) if m else (None, None, None)
            rec["used_by"] = sorted(k for k, s in used.items() if rid in s)
            try:
                cfg = Config.from_stored_yaml(d / "config.yaml")
            except Exception as exc:          # noqa: BLE001
                rec["config_error"] = type(exc).__name__
                rows.append(rec)
                continue
            rec["layout_v3"] = match_layout(v3.layouts, cfg)
            rec["bundle"] = all(getattr(cfg, k, None) == v for k, v in BUNDLE.items())
            rec["population"] = cm.population_of(d)
            for k in KEYS:
                v = getattr(cfg, k, None)
                rec[k] = v if isinstance(v, (int, float, str, bool, type(None))) else str(v)
            fs = getattr(cfg, "FOLD_STARTS", None)
            rec["fold_start"] = (fs[cfg.FOLD_INDEX] if fs and isinstance(cfg.FOLD_INDEX, int)
                                 and -len(fs) <= cfg.FOLD_INDEX < len(fs) else None)
            rows.append(rec)
    Path(args.out).write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    print("runs with health fields:", len(rows), "| stores:", len(STORES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
