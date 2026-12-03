"""NT-312 (1): tabulate the six runs (and the stored reference cell) and the spread per mode.

Reads OUT/driver_log.jsonl and each store's cell directory. Writes OUT/summary.json and prints markdown tables.
CPU only (h5py for the weight hash; no TensorFlow).
"""
import csv
import hashlib
import json
import statistics
from pathlib import Path

import h5py
import numpy as np

OUT = Path("D:/Разобрать/nt/neural_trade/runs/experiments/nt312_determinism")
REF = Path("D:/Разобрать/nt/neural_trade/runs/scenarios/monitor_v2_noprobe/"
           "20261203T153645Z-31e4106a-f4bc6c8b-noprobe__f-10__s0-97af37")
KEYS = ["h0/direction/auc", "h1/direction/auc", "h2/direction/auc", "h1/variance/crps"]


def weights_hash(path: Path):
    if not path.exists():
        return None
    h = hashlib.sha256()
    names = []
    with h5py.File(path, "r") as f:
        f.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
        for n in sorted(names):
            a = np.asarray(f[n])
            h.update(n.encode())
            h.update(a.tobytes())
    return h.hexdigest()[:16]


def cell(d: Path):
    st = json.load(open(d / "status.json"))
    res = json.load(open(d / "result.json"))
    rows = list(csv.DictReader(open(d / "training_log.csv")))
    vl = [r["val_loss"] for r in rows]  # strings: full repr as written
    e0 = rows[0]
    e0_keys = ["loss", "val_loss", "dir_loss", "crps_loss", "nll_loss", "point_loss", "val_dir_loss", "val_crps_loss"]
    rec = {
        "run_id": d.name,
        "epochs": len(rows),
        "val_loss": vl,
        "epoch0": {k: e0[k] for k in e0_keys if k in e0},
        "weights_epoch": st.get("weights_epoch"),
        "weights_val_loss": st.get("weights_val_loss"),
        "sec_per_step": st.get("sec_per_step"),
        "elapsed_s": st.get("elapsed_seconds"),
        "scores": {k: res["scores"].get(k) for k in KEYS},
        "weights_sha": weights_hash(d / "weights.h5"),
    }
    steps = d / "steps.jsonl"
    if steps.exists():
        rec["step_losses"] = [json.loads(x)["loss"] for x in open(steps)][:5]
    return rec


def main():
    runs = []
    for line in open(OUT / "driver_log.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r.get("event") != "run_end":
            continue
        store = Path(r["store"])
        dirs = [p for p in (store / "scenarios").glob("*/*") if (p / "result.json").exists()]
        if not dirs:
            runs.append({"mode": r["mode"], "k": r["k"], "failed": True, "store": str(store)})
            continue
        c = cell(dirs[0])
        c.update(mode=r["mode"], k=r["k"], wall_s=r["wall_s"], cpu_during=r["cpu_pct_during_median"])
        runs.append(c)
    ref = cell(REF)
    ref.update(mode="ref", k=0)
    summary = {"runs": runs, "reference": ref, "spread": {}}
    for mode in ("D", "N"):
        rs = [r for r in runs if r["mode"] == mode and not r.get("failed")]
        if not rs:
            continue
        sp = {}
        for k in KEYS:
            v = [r["scores"][k] for r in rs]
            sp[k] = {"min": min(v), "max": max(v), "range": max(v) - min(v),
                     "sd": statistics.stdev(v) if len(v) > 1 else None}
        for k in ("weights_val_loss", "sec_per_step"):
            v = [float(r[k]) for r in rs]
            sp[k] = {"min": min(v), "max": max(v), "range": max(v) - min(v),
                     "sd": statistics.stdev(v) if len(v) > 1 else None, "mean": statistics.mean(v)}
        sp["val_loss_seqs_identical"] = len({tuple(r["val_loss"]) for r in rs}) == 1
        sp["epoch0_identical"] = len({json.dumps(r["epoch0"], sort_keys=True) for r in rs}) == 1
        sp["weights_identical"] = len({r["weights_sha"] for r in rs}) == 1
        sp["scores_identical"] = len({json.dumps(r["scores"], sort_keys=True) for r in rs}) == 1
        sp["served_epochs"] = [r["weights_epoch"] for r in rs]
        summary["spread"][mode] = sp
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
    print("| run | mode | epochs | served ep | best val_loss | ep0 loss | ep0 val_loss | AUC h0 | AUC h1 | AUC h2 | "
          "CRPS h1 | s/step | weights sha |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in runs + [ref]:
        if r.get("failed"):
            print(f"| {r['mode']}{r['k']} | failed | | | | | | | | | | | |")
            continue
        s = r["scores"]
        print(f"| {r['mode']}{r['k']} | {r['run_id'][:28]} | {r['epochs']} | {r['weights_epoch']} | "
              f"{r['weights_val_loss']!r} | {r['epoch0'].get('loss')} | {r['epoch0'].get('val_loss')} | "
              f"{s[KEYS[0]]:.6f} | {s[KEYS[1]]:.6f} | {s[KEYS[2]]:.6f} | {s[KEYS[3]]:.4f} | "
              f"{r['sec_per_step']:.4f} | {r['weights_sha']} |")
    print()
    for r in runs + [ref]:
        if not r.get("failed"):
            print(r["mode"], r["k"], "val_loss:", " ".join(r["val_loss"]))
    print()
    print(json.dumps(summary["spread"], indent=1))


if __name__ == "__main__":
    main()
