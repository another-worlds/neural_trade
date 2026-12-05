"""NT-415: summarise the timing runs (runs.tsv, timing_<run>.json, gpu_<run>.csv, each run's metrics.jsonl).

Per run and per arm, over epochs 1-5 (epoch 0 holds the graph build):
  epoch_s     metrics.jsonl epoch_seconds (the trainer's own number)
  train_s     t_blast - t_begin           (training batches, host clock)
  first_b_s   t_b1 - t_begin              (first batch incl. the per-epoch iterator start)
  steady_ms   (t_blast - t_b1) / (n - 1)  (per step, batches 2..n)
  sync_s      t_test0 - t_blast           (between the last batch and the validation pass: train-end callbacks)
  val_s       t_test1 - t_test0           (validation pass)
  end_s       t_end - t_test1             (epoch-end callbacks before the timer: loggers, checkpoint, monitor ...)
  monitor     the monitor's own seconds per epoch (arm A)
and the GPU samples during the epochs (clocks, power, pstate, throttle reasons).
Writes summary.json and summary.txt next to this file.
"""
import csv
import glob
import json
import statistics as st
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent


def med(xs):
    return round(st.median(xs), 3) if xs else None


def stats(xs):
    return {"median": med(xs), "min": round(min(xs), 3), "max": round(max(xs), 3)} if xs else None


def gpu(run):
    p = HERE / f"gpu_{run}.csv"
    rows = []
    with open(p, encoding="utf-8") as fh:
        for r in csv.reader(fh):
            if not r or r[0].startswith("timestamp") or len(r) < 9:
                continue
            try:
                rows.append({"sm": float(r[1].split()[0]), "mem": float(r[2].split()[0]),
                             "power": float(r[3].split()[0]), "pstate": r[4].strip(), "temp": float(r[5]),
                             "util": float(r[6].split()[0]), "fb": float(r[7].split()[0]), "thr": r[8].strip()})
            except (ValueError, IndexError):
                continue
    busy = [r for r in rows if r["util"] >= 20]
    thr = {}
    for r in busy:
        thr[r["thr"]] = thr.get(r["thr"], 0) + 1
    return {"n_samples": len(rows), "n_busy(util>=20)": len(busy),
            "sm_clock_busy": stats([r["sm"] for r in busy]), "mem_clock_busy": stats([r["mem"] for r in busy]),
            "power_busy": stats([r["power"] for r in busy]), "util_busy": stats([r["util"] for r in busy]),
            "temp_max": max((r["temp"] for r in rows), default=None),
            "pstates_busy": sorted({r["pstate"] for r in busy}), "throttle_reasons_busy": thr}


def run_dir(run):
    hits = glob.glob(str(HERE / "stores" / run / "scenarios" / "*" / "*control__f-4__s0*" / "metrics.jsonl"))
    return Path(hits[0]).parent if hits else None


def main():
    runs = list(csv.DictReader(open(HERE / "runs.tsv", encoding="utf-8"), delimiter="\t"))
    out, per_arm = {"runs": {}}, {}
    for r in runs:
        run, arm = r["run"], r["arm"]
        d = run_dir(run)
        rec = {"arm": arm, "wall_s": float(r["wall_s"]), "exit": r["exit"], "cpu_before": [r["cpu1"], r["cpu2"]],
               "cpu_during_mean": r["cpu_during_mean"], "cell": d.name if d else None}
        if d:
            m = [json.loads(ln) for ln in open(d / "metrics.jsonl", encoding="utf-8")]
            es = [x["epoch_seconds"] for x in m if "epoch_seconds" in x]
            rec["epoch_seconds_all"] = [round(x, 2) for x in es]
            rec["epoch_s"] = stats(es[1:6])
            stj = json.load(open(d / "status.json", encoding="utf-8"))
            rec["status_sec_per_step"] = stj.get("sec_per_step")
        tp = HERE / f"timing_{run}.json"
        if tp.exists():
            t = json.load(open(tp, encoding="utf-8"))
            ep = [e for e in t["epochs"] if 1 <= e["epoch"] <= 5]
            rec["n_batches"] = sorted({e["n_batches"] for e in t["epochs"]})
            rec["train_s"] = stats([e["t_blast"] - e["t_begin"] for e in ep])
            rec["first_b_s"] = stats([e["t_b1"] - e["t_begin"] for e in ep])
            rec["steady_ms_per_step"] = stats([1000 * (e["t_blast"] - e["t_b1"]) / (e["n_batches"] - 1) for e in ep])
            rec["sync_s"] = stats([e["t_test0"] - e["t_blast"] for e in ep if "t_test0" in e])
            rec["val_s"] = stats([e["t_test1"] - e["t_test0"] for e in ep if "t_test1" in e])
            rec["end_s"] = stats([e["t_end"] - e["t_test1"] for e in ep if "t_test1" in e])
            rec["timer_epoch_s"] = stats([e["t_end"] - e["t_begin"] for e in ep])
            gaps = [b["t_begin"] - a["t_end"] for a, b in zip(t["epochs"], t["epochs"][1:]) if 1 <= b["epoch"] <= 5]
            rec["between_epochs_s"] = stats(gaps)
            mc = t.get("monitor_epoch_costs")
            if mc:
                mc = mc[1:6]
                rec["monitor_batch_s"] = stats([c["monitor_batch_s"] for c in mc])
                rec["monitor_epoch_end_s"] = stats([c["monitor_epoch_end_s"] for c in mc])
        if (HERE / f"gpu_{run}.csv").exists():
            rec["gpu"] = gpu(run)
        out["runs"][run] = rec
        per_arm.setdefault(arm, []).append(rec)
    out["arms"] = {}
    for arm, recs in sorted(per_arm.items()):
        def pool(key, sub="median"):
            return [x[key][sub] for x in recs if x.get(key)]
        out["arms"][arm] = {k: med(pool(k)) for k in ("epoch_s", "train_s", "first_b_s", "steady_ms_per_step", "sync_s",
                                                       "val_s", "end_s", "timer_epoch_s", "between_epochs_s",
                                                       "monitor_batch_s", "monitor_epoch_end_s")}
        out["arms"][arm]["epoch_s_all_runs_epochs1to5"] = sorted(
            round(x, 2) for r in recs for x in (r.get("epoch_seconds_all") or [])[1:6])
        out["arms"][arm]["n_runs"] = len(recs)
    out["gpu_seconds_used"] = sum(float(r["wall_s"]) for r in runs)
    out["written"] = datetime.now().isoformat(timespec="seconds")
    json.dump(out, open(HERE / "summary.json", "w", encoding="utf-8"), indent=1)
    lines = []
    for arm, a in out["arms"].items():
        lines.append(f"arm {arm}: " + ", ".join(f"{k} {v}" for k, v in a.items()))
    for run, rec in out["runs"].items():
        g = rec.get("gpu", {})
        lines.append(f"{run}: epoch_s {rec.get('epoch_s')} steady_ms {rec.get('steady_ms_per_step')} val_s "
                     f"{rec.get('val_s')} end_s {rec.get('end_s')} sm {g.get('sm_clock_busy')} power "
                     f"{g.get('power_busy')} util {g.get('util_busy')} thr {g.get('throttle_reasons_busy')} cpu "
                     f"{rec.get('cpu_before')}/{rec.get('cpu_during_mean')}")
    lines.append(f"GPU seconds used: {out['gpu_seconds_used']:.0f}")
    (HERE / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
