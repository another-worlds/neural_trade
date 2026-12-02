"""Training speed of the funnel_night_v1 cells (D-018 evidence for the hygiene bundle; lead, 2026-12-02).

The cells ran variant-major (control first, then hygiene), so arm and time of night are confounded, and
the machine was loaded by other work at times (qa-deep check 8; NT-324). This script does not pair cells.
It compares the floor each arm reaches when the machine is quiet:

- per cell: the median of the per-epoch ``sec_per_step`` in ``metrics.jsonl`` over epochs 2 and later
  (epoch 1 carries graph tracing); ``status.json`` holds only the last epoch;
- per arm: the minimum, and the median of the 9 fastest cells (control and hygiene have 24 cells each,
  9 in the screen and 15 in the confirmation, so the selection is equal-sized);
- the timeline: every cell in launch order, so the slow periods can be seen to hit both arms.

Usage: python speed_cells.py <checkout root>  (writes speed_cells.txt and speed_cells.json next to this file)
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = Path(__file__).with_name("speed_cells.txt")
STORES = ("funnel_night_v1_screen", "funnel_night_v1_confirm", "funnel_night_v1_attrib")


def cells():
    rows = []
    for store in STORES:
        for d in sorted((ROOT / "runs" / "scenarios" / store).glob("2026*")):
            m = d / "metrics.jsonl"
            if not (d.is_dir() and m.exists()):
                continue
            eps = []
            for line in m.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("sec_per_step") is not None and "epoch" in r:
                    eps.append((int(r["epoch"]), float(r["sec_per_step"])))
            later = [s for e, s in eps if e >= 1]
            if not later:
                continue
            key = d.name.split("-", 3)[3].rsplit("-", 1)[0]          # <arm>__f<fold>__s<seed>
            arm, rest = key.split("__f")
            fold, seed = rest.split("__s")
            rows.append(dict(store=store.replace("funnel_night_v1_", ""), stamp=d.name.split("-")[0], arm=arm,
                             fold=int(fold), seed=int(seed), med=st.median(later), epochs=len(eps)))
    return sorted(rows, key=lambda r: r["stamp"])


def main():
    rows = cells()
    out = ["# funnel_night_v1: training speed per cell (median sec_per_step over epochs >= 2)", ""]
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], []).append(r["med"])
    out.append(f"{'arm':10} {'n':>3} {'min':>7} {'fastest-9 median':>17} {'all median':>11} {'max':>7}")
    for arm in ("control", "skipfix", "hygiene", "hyg_noVC", "hyg_noTIN", "hyg_noLET"):
        v = sorted(by_arm.get(arm, []))
        if not v:
            continue
        out.append(f"{arm:10} {len(v):>3} {v[0]:>7.4f} {st.median(v[:9]):>17.4f} {st.median(v):>11.4f} {v[-1]:>7.4f}")
    c9, h9 = sorted(by_arm["control"])[:9], sorted(by_arm["hygiene"])[:9]
    out += ["", f"hygiene / control, fastest-9 medians: {st.median(h9) / st.median(c9):.4f}; "
                f"minima: {min(h9) / min(c9):.4f}",
            "Quiet floor of the whole night (all 84 cells): "
            f"{min(r['med'] for r in rows):.4f}; cells within 1% of it: "
            + ", ".join(f"{a} {sum(1 for r in rows if r['arm'] == a and r['med'] <= 1.01 * min(x['med'] for x in rows))}"
                        f"/{len(by_arm[a])}" for a in by_arm),
            "", "Timeline (UTC launch stamp; local time is UTC+5):"]
    for r in rows:
        flag = "  slow" if r["med"] > 1.02 * min(x["med"] for x in rows) else ""
        out.append(f"  {r['stamp']}  {r['store']:7} {r['arm']:10} f{r['fold']:>3} s{r['seed']}  {r['med']:.4f}{flag}")
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    floor = min(r["med"] for r in rows)
    summary = {"ratio_fastest9": st.median(h9) / st.median(c9), "ratio_min": min(h9) / min(c9), "floor": floor,
               "n_slow": sum(1 for r in rows if r["med"] > 1.02 * floor), "n_cells": len(rows),
               "arms": {a: {"n": len(v), "min": min(v), "fastest9": st.median(sorted(v)[:9]), "median": st.median(v)}
                        for a, v in by_arm.items()}}
    OUT.with_suffix(".json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(out[:16]))


if __name__ == "__main__":
    main()
