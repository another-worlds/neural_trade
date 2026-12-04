"""NT-357 GPU follow-up: per-epoch table of the full-block overfit run, replayed under v3 and v2 (soft mode).

    PYTHONPATH=D:/Разобрать/nt/nt_exp_357/src python runs/experiments/nt357_full_overfit/analyse.py <run_dir>
"""
import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT / "scripts"))
import calibrate_monitor as cm  # noqa: E402
from neural_trade.training.monitor import MonitorCore, load_thresholds  # noqa: E402

OVERFIT = ("gap_growth", "val_far_below_baseline")


def jsonl(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []


def replay(run, th):
    core = MonitorCore(th, cm.run_context(run, thresholds=th), mode="soft")
    per = []
    for r in cm.read_rows(run / "metrics.jsonl"):
        before = {n: len(core.values.get(n, [])) for n in OVERFIT}
        nal = len(core.log.alarms)
        core.observe_epoch(r)
        vals = {n: (core.values[n][-1] if len(core.values.get(n, [])) > before[n] else None) for n in OVERFIT}
        fired = sorted({a.detector for a in core.log.alarms[nal:] if a.severity in ("soft", "hard")})
        per.append((r, vals, fired))
    return core, per


def main():
    run = Path(sys.argv[1])
    v3 = load_thresholds(str(WT / "configs/monitor_thresholds_v3.yaml"))
    v2 = load_thresholds(str(WT / "configs/monitor_thresholds_v2.yaml"))
    c3, p3 = replay(run, v3)
    c2, p2 = replay(run, v2)
    out = {"run": run.name, "layout_v3": c3.layout, "layout_v2": c2.layout,
           "thresholds_v3": {n: v3.spec(n, layout=c3.layout)["threshold"] for n in OVERFIT},
           "thresholds_v2": {n: v2.spec(n, layout=c2.layout)["threshold"] for n in OVERFIT},
           "fired_v3": c3.fired, "fired_v2": c2.fired, "per_epoch": []}
    first = {n: None for n in OVERFIT}
    for (r, vals, f3), (_, _, f2) in zip(p3, p2):
        e = int(r.get("epoch", -1)) + 1   # 1-based, as the live alarms count
        out["per_epoch"].append({"epoch": e, "loss": r.get("loss"), "val_loss": r.get("val_loss"),
                                 "lr": r.get("lr") or r.get("learning_rate"), **vals,
                                 "fired_v3": f3, "fired_v2": f2})
        for n in OVERFIT:
            if n in f3 and first[n] is None:
                first[n] = e
    out["first_firing_epoch_v3"] = first
    out["peak"] = {n: max((x[n] for x in out["per_epoch"] if x[n] is not None), default=None) for n in OVERFIT}
    out["live_alarms"] = [{k: a.get(k) for k in ("detector", "severity", "epoch", "value", "threshold")}
                          for a in jsonl(run / "alarms.jsonl")]
    vl = [x["val_loss"] for x in out["per_epoch"]]
    out["best_val_epoch"] = out["per_epoch"][vl.index(min(vl))]["epoch"] if vl else None
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
