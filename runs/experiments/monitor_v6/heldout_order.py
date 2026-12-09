"""NT-421 (monitor_v6): the fresh windows and the fixed order of the held-out cells.

Pure Python (json, re, datetime). Writes heldout_order.txt beside this file.

- The grids (SPEC appendix) are NT-356's: five FOLD_STARTS lists at 44,553-minute spacing, read here from the
  scenario files that define them, and checked against the spacing.
- A window (grid, fold) is legitimate when its OOS block is a tile already used (the fold audit,
  runs/experiments/nt107_nt395_s2/fold_audit.txt): folds -10..-2 on B, H1 and A; -10..-6 on H2 and B'.
- It is fresh when no probe-on cell ran on it: the windows of NT-356's stored probe-on cells (runs/scenarios/
  monitor_v5_*) are read from their config.yaml and left out.
- Order: the fresh windows sorted by the start of their training block, then taken at the positions floor(n v_i) of
  the base-2 van der Corput sequence v_0, v_1, ..., skipping a position already taken, so that any prefix spreads over
  the year.

Run (from any directory):
    PYTHONIOENCODING=utf-8 C:/Users/Step/miniforge3/envs/nt/python runs/experiments/monitor_v6/heldout_order.py
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SPACING = timedelta(minutes=44553)
LOCKBOX = "2026-07-22T20:12:00"
# grid -> (the scenario file that defines it, its seed in NT-356's convention)
GRIDS = {
    "B": ("monitor_v2_noprobe", 0),
    "H1": ("monitor_oos_v1_bt_h1", 11),
    "A": ("funnel_night_v1_screen", 0),
    "H2": ("monitor_oos_v1_bt_h2", 12),
    "B'": ("funnel_night_v1_confirm", 0),
}
LEGAL = {"B": range(-10, -1), "H1": range(-10, -1), "A": range(-10, -1), "H2": range(-10, -5),
         "B'": range(-10, -5)}
PROBE_ON_SCENARIOS = ("monitor_v5_cal_b", "monitor_v5_cal_a", "monitor_v5_ho_h1", "monitor_v5_ho_h2",
                      "monitor_v5_pilot", "monitor_v5_inject")
# SPEC "The cells": slots 4-7 and 10-27, in launch order
SPEC_ORDER = ["H2:-10", "H2:-7", "B':-9", "A:-5", "B:-9", "H2:-6", "B':-8", "B:-3", "B':-10", "B':-7", "B:-8", "H1:-4",
              "H2:-9", "H1:-5", "H1:-7", "H1:-3", "H1:-9", "B':-6", "H1:-8", "A:-4", "A:-7", "H1:-2"]


def fold_starts(scenario: str) -> list:
    text = (ROOT / "configs" / "scenarios" / f"{scenario}.yaml").read_text(encoding="utf-8")
    m = re.search(r"FOLD_STARTS:\s*\[([^\]]*)\]", text, flags=re.S)
    return re.findall(r'"([0-9T:-]+)"', m.group(1))


def radical_inverse(i: int) -> float:
    v, denom = 0.0, 1.0
    while i:
        denom *= 2
        v += (i & 1) / denom
        i >>= 1
    return v


def main() -> None:
    lines = []
    p = lines.append
    starts = {}
    for g, (scen, _) in GRIDS.items():
        fs = fold_starts(scen)
        assert len(fs) == 10 and fs[9] == LOCKBOX, (g, fs)
        base = datetime.fromisoformat(fs[0])
        for i in range(9):                                   # folds -10..-2 at the spacing; index 9 is the lockbox
            assert datetime.fromisoformat(fs[i]) == base + i * SPACING, (g, i, fs[i])
        starts[g] = fs
    grid_of = {fs[0]: g for g, fs in starts.items()}
    probe_on = set()
    for scen in PROBE_ON_SCENARIOS:
        for cell in (ROOT / "runs" / "scenarios" / scen).glob("2026*"):
            text = (cell / "config.yaml").read_text(encoding="utf-8")
            if not re.search(r"^PROBE_GRADIENTS: true", text, flags=re.M):
                continue                                     # the pilot's probe-off cell
            first = re.search(r"^FOLD_STARTS: \['([^']+)'", text, flags=re.M).group(1)
            fold = int(re.search(r"^FOLD_INDEX: (-?\d+)", text, flags=re.M).group(1))
            probe_on.add((grid_of[first], fold))
    fresh = sorted((datetime.fromisoformat(starts[g][f + 10]), g, f)
                   for g in GRIDS for f in LEGAL[g] if (g, f) not in probe_on)
    n = len(fresh)
    p("NT-421 monitor_v6: the fresh windows and the held-out order (heldout_order.py).")
    p("Probe-on windows already run (NT-356): " + ", ".join(f"{g}:{f}" for g, f in sorted(probe_on)))
    p(f"Fresh windows, sorted by the start of the training block: {n}")
    for i, (t, g, f) in enumerate(fresh):
        p(f"  position {i:2d}: {g}:{f} train from {t:%Y-%m-%dT%H:%M} seed {GRIDS[g][1]}")
    order, taken, i = [], set(), 0
    while len(order) < n:
        pos = int(radical_inverse(i) * n)
        if pos not in taken:
            taken.add(pos)
            order.append(pos)
        i += 1
    names = [f"{fresh[q][1]}:{fresh[q][2]}" for q in order]
    p("Order (time positions): " + str(order))
    p("Order: " + ", ".join(names))
    for k in (12, 13, 14, 15, 22):
        grids: dict = {}
        for q in order[:k]:
            grids[fresh[q][1]] = grids.get(fresh[q][1], 0) + 1
        p(f"  first {k}: time positions {min(order[:k])}-{max(order[:k])}; per grid {json.dumps(grids)}")
    assert names == SPEC_ORDER, "the order differs from SPEC 'The cells'"
    p("The order equals SPEC 'The cells' (slots 4-7, then 10-27).")
    (HERE / "heldout_order.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
