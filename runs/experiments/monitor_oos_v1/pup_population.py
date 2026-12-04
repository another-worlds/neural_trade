"""monitor_oos_v1 (NT-370): p_up_collapsed on the reference layout's stored runs, IN SAMPLE (v3's 54 calibration runs).

Information for the SPEC's population decision, run before the SPEC was written: per run, the network (the D-073
bundle or not), the code, the epochs, and p_up_collapsed's statistic per evaluated epoch (the share of the minority
call on the validation block at the horizon where it is smallest), with the validation base rate and the mean P(up)
at that horizon. Every run here was in v3's calibration set; nothing here is out of sample.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python runs/experiments/monitor_oos_v1/pup_population.py \
        --out runs/experiments/monitor_oos_v1/pup_population.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[2]
sys.path.insert(0, str(WORKTREE / "scripts"))

import neural_trade  # noqa: E402,F401
import calibrate_monitor as cm  # noqa: E402
from neural_trade.training.monitor import _p_up_collapsed  # noqa: E402

MAIN_RUNS = Path("D:/Разобрать/nt/neural_trade/runs")
BUNDLE = {"DIRECTION_SKIP_INIT": "logistic", "DIRECTION_SKIP_STANDARDIZE": True, "DIRECTION_DEEP_ZERO_INIT": True,
          "VARIANCE_CONTEXT": True, "TRUNK_INPUT_NORM": "standardize", "LAMBDA_EXTENDED_TREND": 0.0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ref = json.loads((MAIN_RUNS / "impl_logs/nt-357/calibration/reference_runs.json").read_text(encoding="utf-8"))["runs"]
    out = []
    for rel in ref:
        d = MAIN_RUNS / rel
        rows = cm.read_rows(d / "metrics.jsonl")
        cfg = cm.stored_config(d)
        bundle = all(getattr(cfg, k, None) == v for k, v in BUNDLE.items()) if cfg is not None else None
        per_epoch = []
        for i in range(len(rows)):
            res = _p_up_collapsed(rows[: i + 1], {"min_epoch": 2}, {})
            if res is None or isinstance(res, str):
                continue
            val, detail = res
            h = detail.split(" at h")[1].split(" ")[0]
            r = rows[i]
            per_epoch.append({"epoch": i + 1, "value": round(val, 5), "horizon": int(h),
                              "pred_up_rate": r.get(f"val_pred_up_rate_h{h}"),
                              "true_up_rate": r.get(f"val_true_up_rate_h{h}"),
                              "mean_dir_prob": r.get(f"val_mean_dir_prob_h{h}")})
        out.append({"run": rel, "bundle": bundle, "code": d.name.split("-")[1], "epochs": len(rows),
                    "skip_init": getattr(cfg, "DIRECTION_SKIP_INIT", None),
                    "skip_standardize": getattr(cfg, "DIRECTION_SKIP_STANDARDIZE", None),
                    "per_epoch": per_epoch,
                    "statistic": min((e["value"] for e in per_epoch), default=None),
                    "fires_at_0.02": any(e["value"] < 0.02 for e in per_epoch)})
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    ev = [r for r in out if r["statistic"] is not None]
    for grp, sel in (("bundle", [r for r in ev if r["bundle"]]), ("not bundle", [r for r in ev if not r["bundle"]])):
        st = sorted(r["statistic"] for r in sel)
        print(f"{grp}: evaluated {len(sel)}, fire {sum(r['fires_at_0.02'] for r in sel)}; statistic min {st[0] if st else None}"
              f" median {st[len(st) // 2] if st else None} max {st[-1] if st else None}")
    for r in ev:
        if r["fires_at_0.02"]:
            worst = min(r["per_epoch"], key=lambda e: e["value"])
            print("fires:", r["run"].split("/")[-1], r["code"], "bundle", r["bundle"], "epochs", r["epochs"], worst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
