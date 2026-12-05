"""lr_range_v3: the REPORT's tables from the recorded files (no TensorFlow): the driver's record
(``driver_timing.jsonl``), every run directory's ``lr_range.json`` and ``lr_range_curve.csv``, and, when given, the
band file. Descriptive: the band and its rule are the package's and ``check_band.py``'s.

    python runs/experiments/lr_range_v3/summarize.py [--band configs/lr_bands_v2.yaml] [--out summary.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

STUDY = Path(__file__).resolve().parent
K_CONFIGURED = 74          # 5e-3 on the default grid (k = 73.98)


def load_runs(sub: str):
    out = []
    for d in sorted((STUDY / sub).glob("*")):
        if (d / "lr_range.json").exists():
            s = json.loads((d / "lr_range.json").read_text(encoding="utf-8"))
            with open(d / "lr_range_curve.csv", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            out.append((d, s, rows))
    return out


def fmt(x, spec=".4g"):
    return "-" if x is None else format(x, spec)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    record = [json.loads(line) for line in (STUDY / "driver_timing.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    by_run = {}
    for step in record:
        for t in step["tests"]:
            by_run[t["run_id"]] = {"step": step["step"], "cpu_before": step["machine_before"]["cpu_pct_5s"],
                                   "cpu_during_sweeps": step.get("cpu_during_sweeps"),
                                   "commit_peak_gb": step["commit_peak_gb"], "c_free_min_gb": step.get("c_free_min_gb"),
                                   "gpu_util_mean": (step.get("gpu_during") or {}).get("util_mean"),
                                   "gpu_mem_max_mb": (step.get("gpu_during") or {}).get("mem_max_mb")}
    summary = {"timing": [], "tests": [], "gpu": {}}
    print("== timings (s)")
    print("| run | step | slice | seed | det | gpu_part_s | build | calib | trace | eval trace | sweep main | sweep ind |"
          " sec/step | sec/eval | preflight | CPU before / sweeps | commit peak |")
    total_gpu = 0.0
    for sub in ("runs", "timing_runs"):
        for _d, s, _rows in load_runs(sub):
            tm = s["timing"]
            r = by_run.get(s["run_id"], {})
            total_gpu += tm["gpu_part_s"]
            cpu_sw = (r.get("cpu_during_sweeps") or {}).get("mean")
            line = {"run": s["run_id"], "dir": sub, "step": r.get("step"), "slice": s["layout"]["DATA_END"],
                    "seed": s["seed"], "det": s["sweep"].get("deterministic_gru"), "timing": tm,
                    "cpu_before": r.get("cpu_before"), "cpu_sweeps_mean": cpu_sw,
                    "commit_peak_gb": r.get("commit_peak_gb"), "gpu_util_mean": r.get("gpu_util_mean"),
                    "gpu_mem_max_mb": r.get("gpu_mem_max_mb")}
            summary["timing"].append(line)
            print(f"| {s['run_id']} | {r.get('step')} | {s['layout']['DATA_END'][:10]} | {s['seed']} | "
                  f"{s['sweep'].get('deterministic_gru')} | {tm['gpu_part_s']:.1f} | {tm['build_s']:.1f} | "
                  f"{tm['calib_s']:.1f} | {fmt(tm.get('trace_s'), '.1f')} | {fmt(tm.get('eval_trace_s'), '.1f')} | "
                  f"{tm['sweep_s'].get('main', 0):.1f} | {tm['sweep_s'].get('indicator', 0):.1f} | "
                  f"{tm['sec_per_step']:.4f} | {fmt(tm.get('sec_per_eval'), '.4f')} | {tm['preflight_s']:.1f} | "
                  f"{r.get('cpu_before')}% / {cpu_sw}% | {r.get('commit_peak_gb')} |")
    walls = [step["wall_s"] for step in record]
    summary["gpu"] = {"gpu_part_s_total": total_gpu, "gpu_part_min_total": total_gpu / 60,
                      "driver_wall_s_total": sum(walls), "driver_wall_min_total": sum(walls) / 60}
    print(f"GPU: gpu_part_s total {total_gpu:.1f} s = {total_gpu / 60:.2f} min; the driver's wall with the GPU held "
          f"{sum(walls):.1f} s = {sum(walls) / 60:.2f} min")
    band_tests = [x for x in summary["timing"] if x["dir"] == "runs"]
    if band_tests:
        g = [x["timing"]["gpu_part_s"] for x in band_tests]
        sp = [x["timing"]["sec_per_step"] for x in band_tests]
        se = [x["timing"]["sec_per_eval"] for x in band_tests]
        print(f"band tests: gpu_part_s {min(g):.1f}-{max(g):.1f} (median {statistics.median(g):.1f}); sec/step "
              f"{min(sp):.4f}-{max(sp):.4f} (median {statistics.median(sp):.4f}); sec/eval {min(se):.4f}-{max(se):.4f}"
              f" (median {statistics.median(se):.4f})")

    print("\n== per test (band runs and timing runs)")
    for sub in ("runs", "timing_runs"):
        for _d, s, rows in load_runs(sub):
            rec = {"run": s["run_id"], "dir": sub, "slice": s["layout"]["DATA_END"], "seed": s["seed"],
                   "det": s["sweep"].get("deterministic_gru"), "n_train": s["layout"]["n_train"],
                   "identity": s["identity"], "preflight": s["preflight"], "groups": {}}
            for gname, gs in s["groups"].items():
                gr = [x for x in rows if x["group"] == gname]
                ev = [float(x["eval_loss"]) for x in gr]
                flat = max(abs(e / ev[0] - 1.0) for e in ev[:41]) if ev and ev[0] else None
                band = gs.get("band") or {}
                fc = gs.get("frozen_check") or {}
                rec["groups"][gname] = {
                    "status": gs["status"], "steps": gs["steps"], "k_min": gs["k_min"], "lr_at_min": gs["lr_at_min"],
                    "k_diverge": gs["k_diverge"], "lr_diverge": gs["lr_diverge"], "diverged_on": gs["diverged_on"],
                    "descent": gs["descent"], "rebound": gs["rebound"], "lower": band.get("lower"),
                    "upper": band.get("upper"), "upper_censored": band.get("upper_censored"),
                    "eval_first": gs.get("eval_loss_first"), "eval_min_smoothed": gs.get("smoothed_min"),
                    "masked_eval_max": max(int(float(x["masked_eval"])) for x in gr),
                    "masked_train_max": max(int(float(x["masked_train"])) for x in gr),
                    "ind_logit_move_at_min": gs.get("ind_logit_move_at_min"),
                    "ind_logit_move_at_configured": gs.get("ind_logit_move_at_configured"),
                    "flat_start_max_rel_k40": flat,
                    "frozen_unchanged": gs.get("frozen_group_unchanged"), "frozen_group": fc.get("group"),
                    "frozen_n_vars": fc.get("n_variables"), "frozen_n_changed": fc.get("n_changed"),
                    "non_trainable_unchanged": fc.get("non_trainable_unchanged"),
                    "swept_max_abs_change": fc.get("swept_max_abs_change")}
            summary["tests"].append(rec)
            m, i = rec["groups"]["main"], rec["groups"]["indicator"]
            print(f"{sub[:6]} {rec['slice'][:10]} s{rec['seed']} det={rec['det']} n_train={rec['n_train']} | "
                  f"main {m['status']} k_min {m['k_min']} edge {fmt(m['lower'])} k_div {m['k_diverge']} "
                  f"descent {m['descent']:.3f} rebound {fmt(m['rebound'], '.3f')} | ind {i['status']} k_min {i['k_min']} "
                  f"edge {fmt(i['lower'])} descent {i['descent']:.3f} rebound {fmt(i['rebound'], '.4f')} "
                  f"move@min {fmt(i['ind_logit_move_at_min'], '.3f')} move@k74 {fmt(i['ind_logit_move_at_configured'], '.4f')} "
                  f"flat40 {fmt(i['flat_start_max_rel_k40'], '.2e')} | masked {m['masked_eval_max']}/{i['masked_eval_max']} "
                  f"train {m['masked_train_max']}/{i['masked_train_max']} | frozen {m['frozen_unchanged']}/{i['frozen_unchanged']}")
    if args.band:
        import yaml

        doc = yaml.safe_load(Path(args.band).read_text(encoding="utf-8"))
        e = doc["bands"][0]
        print("\n== band file", args.band, "identity", e["identity"], "n_tests", e["n_tests"], "rule", doc["rule"])
        for g in ("main", "indicator"):
            b = e[g]
            print(g, {k: b.get(k) for k in ("status_counts", "j", "level", "lower_edge_bound", "lower_edge_bound_k",
                                            "upper_edge_bound", "upper_edge_bound_k", "lower_median", "upper_median")})
            edges = sorted(t["lower_edge"] for t in b["tests"] if t["lower_edge"] is not None)
            print("   lower edges given:", [f"{x:.4g}" for x in edges])
            for lr in ((1e-3,) if g == "main" else (5e-3,)):
                lb, ub = b.get("lower_edge_bound"), b.get("upper_edge_bound")
                dl = 20 * math.log10(lb / lr) if lb else None
                du = 20 * math.log10(lr / ub) if ub else None
                print(f"   LR {lr}: steps to L* {fmt(dl, '.3f')} (warn if > 1.5); steps past U* {fmt(du, '.3f')}")
        summary["band"] = e
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
