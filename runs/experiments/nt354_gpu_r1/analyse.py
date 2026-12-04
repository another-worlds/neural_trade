"""NT-354 repair round 1, criterion 5: summarise the probe-on and probe-off GPU cells (light files only).

Per-batch times come from the tqdm "Epoch k: i/43 [..., r batch/s]" lines of each console log: tqdm's rate is a smoothed
rate, so the numbers are indicative (the CPU was loaded).
"""
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT / "store" / "scenarios"
LINE = re.compile(r"Epoch (\d+):\s+\d+%\|[^|]*\|\s*(\d+)/43 \[[^,\]]*,\s*([\d.]+)(batch/s|s/batch)")
GREPS = ["function_optimizer failed", "UnsortedSegmentSum", "Deterministic GPU", "ran out of memory",
         "ResourceExhaustedError"]


def cell(scenario):
    return sorted(d for d in (ROOT / scenario).iterdir() if d.is_dir() and d.name != "specs")[-1]


def gpu_peak(name):
    peak, base = 0, None
    with open(OUT / f"gpu_{name}.csv", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            try:
                mib = int(row[2].strip().split()[0])
            except (IndexError, ValueError):
                continue
            base = mib if base is None else base
            peak = max(peak, mib)
    return peak, base


def batch_rates(log_text):
    """{epoch: [sec per batch at tqdm counter i]} for i >= 2 (counter 1 of epoch 1 includes the graph build)."""
    out = {}
    for ep, i, r, unit in LINE.findall(log_text):
        r = float(r)
        s = 1.0 / r if unit == "batch/s" else r
        if int(i) >= 2:
            out.setdefault(int(ep), []).append(s)
    return out


summary = {}
for scen in ("monitor_v2", "monitor_v2_noprobe"):
    d = cell(scen)
    res = json.loads((d / "result.json").read_text(encoding="utf-8"))
    st = json.loads((d / "status.json").read_text(encoding="utf-8")) if (d / "status.json").exists() else {}
    log = (OUT / f"console_{scen}.log").read_text(encoding="utf-8", errors="replace")
    rates = batch_rates(log)
    rows = list(csv.DictReader(open(d / "training_log.csv", encoding="utf-8"))) if (d / "training_log.csv").exists() else []
    gs = {k: v for r in rows for k, v in r.items() if k.startswith("probe_grad_share_")}
    finite_nonzero = [float(v) for v in gs.values() if v not in ("", None) and math.isfinite(float(v)) and float(v) != 0]
    peak, base = gpu_peak(scen)
    summary[scen] = {
        "run_dir": d.name, "status": res.get("status"),
        "error_type": (res.get("error") or {}).get("type"),
        "sec_per_step_result": res.get("sec_per_step"), "sec_per_step_status": st.get("sec_per_step"),
        "epochs_completed": st.get("epochs_completed"), "elapsed_seconds": st.get("elapsed_seconds"),
        "tqdm_sec_per_batch_median_by_epoch": {e: round(statistics.median(v), 3) for e, v in sorted(rates.items())},
        "grep_counts": {g: log.count(g) for g in GREPS},
        "probe_grad_share_columns": len(gs), "probe_grad_share_nonzero_finite": len(finite_nonzero),
        "gpu_mem_peak_mib": peak, "gpu_mem_first_sample_mib": base,
    }
json.dump(summary, sys.stdout, indent=1)
(OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
