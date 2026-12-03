"""NT-354 criterion 5: summarise the probe-on and probe-off GPU cells (light files only)."""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "store" / "scenarios"
OUT = Path(__file__).resolve().parent


def cell(scenario):
    dirs = sorted(d for d in (ROOT / scenario).iterdir() if d.is_dir() and d.name != "specs")
    return dirs[-1]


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


summary = {}
for scen in ("monitor_v2", "monitor_v2_noprobe"):
    d = cell(scen)
    res = json.loads((d / "result.json").read_text(encoding="utf-8"))
    st = json.loads((d / "status.json").read_text(encoding="utf-8")) if (d / "status.json").exists() else {}
    epochs = [json.loads(line) for line in (d / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    times = [e["time"] for e in epochs if "time" in e]
    epoch_s = [round(b - a, 2) for a, b in zip(times, times[1:])]
    probe_keys = sorted({k for e in epochs for k in e if k.startswith(("probe_", "grad_share", "gshare"))})
    finite = all(isinstance(e.get(k), (int, float)) and math.isfinite(e[k]) for e in epochs for k in probe_keys if k in e)
    peak, base = gpu_peak(scen)
    summary[scen] = {
        "run_dir": d.name, "status": res.get("status"), "error": (res.get("error") or {}).get("message", "")[:300],
        "wall_s": res.get("wall_s"), "sec_per_step": res.get("sec_per_step"),
        "elapsed_seconds": st.get("elapsed_seconds"), "epochs_completed": st.get("epochs_completed"),
        "epoch_interval_s": epoch_s, "n_probe_keys": len(probe_keys), "probe_keys_sample": probe_keys[:12],
        "probe_values_finite": finite, "gpu_mem_peak_mib": peak, "gpu_mem_idle_mib": base,
        "last_epoch_probe": {k: epochs[-1].get(k) for k in probe_keys[:40]},
    }
json.dump(summary, sys.stdout, indent=1)
(OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
