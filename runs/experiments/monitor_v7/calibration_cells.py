"""NT-382: the calibration cells of v7, by the SPEC's rule, from census.json (metadata only: no metric, no alarm and no
overfitting statistic is read). Writes calibration_cells.json and prints the counts. Run:

    python runs/experiments/monitor_v7/calibration_cells.py > runs/experiments/monitor_v7/calibration_cells_stdout.txt

The rule (SPEC "Calibration cells"): a cell calibrates v7 on its layout when an earlier monitor study already used it
(v4's calibration, NT-370's held-out cells, NT-356's and NT-421's cells, NT-357's reference calibration), it is
healthy and not injected, and it is the default network of D-073 (the census's ``bundle``). Every such cell is
development data: its overfitting statistics were seen before this SPEC.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIES = ("v4_calibration", "nt370_held_out", "nt356_v5_cells", "nt421_v6_cells", "v3_reference_calibration")
LAYOUTS = ("binance_timed", "reference")


def window(r):
    return f"timed:{r['fold_start']}" if r.get("fold_start") else f"tscv:{r.get('FOLD_INDEX')}"


def main() -> int:
    runs = json.loads((HERE / "census.json").read_text(encoding="utf-8"))
    out = {lay: [] for lay in LAYOUTS}
    left = collections.Counter()
    for r in runs:
        studies = set(r.get("used_by") or ()) & set(STUDIES)
        if not studies or r.get("layout_v4") not in LAYOUTS:
            continue
        why = []
        if not r.get("healthy"):
            why.append("not healthy")
        if r.get("injected"):
            why.append("injected")
        if (r.get("scenario") or "").endswith("_pc") or "dir_x" in r["rel"]:
            why.append("a positive control (NT-421's injected defect)")
        if r.get("result_status") not in (None, "done"):
            why.append(f"result.json {r.get('result_status')} (NT-370's health rule)")
        if (r.get("EARLY"), r.get("EPOCHS")) not in ((6, 14), (6, 20)):
            why.append(f"not the layouts' schedule (EARLY {r.get('EARLY')}, EPOCHS {r.get('EPOCHS')})")
        if not r.get("bundle"):
            why.append("not the D-073 default network")
        if why:
            left[(r["layout_v4"], ",".join(sorted(studies)), "; ".join(why))] += 1
            continue
        out[r["layout_v4"]].append({"run": r["rel"], "store": r["store"], "window": window(r),
                                    "seed": r.get("SEED"), "studies": sorted(studies),
                                    "EARLY": r.get("EARLY"), "EPOCHS": r.get("EPOCHS")})
    for lay in LAYOUTS:
        cells = sorted(out[lay], key=lambda c: (c["window"], c["run"]))
        out[lay] = cells
        wins = collections.Counter(c["window"] for c in cells)
        by_study = collections.Counter(",".join(c["studies"]) for c in cells)
        early = collections.Counter((c["EARLY"], c["EPOCHS"]) for c in cells)
        print(f"{lay}: {len(cells)} cells on {len(wins)} windows; by study {dict(by_study)}; (EARLY, EPOCHS) "
              f"{dict(early)}")
        print("  windows: " + ", ".join(f"{w} x{n}" for w, n in sorted(wins.items())))
    print("left out (layout, studies, why): runs")
    for k, n in sorted(left.items()):
        print(f"  {k}: {n}")
    (HERE / "calibration_cells.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
