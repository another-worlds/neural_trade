"""NT-382: the numbers the SPEC quotes about the held-out design (fresh windows, the budget test, its power, the GPU
cost). Reads census.json (metadata only) and the stored cell walls of NT-370 and NT-421; no metric, no alarm and no
overfitting statistic of any run. Run:

    python runs/experiments/monitor_v7/design.py > runs/experiments/monitor_v7/design_stdout.txt
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ALPHA = 0.05

# Grid B (NT-333's monitor_v2_noprobe, folds -10..-2) and the five grids beside it, 7,425-7,426 minutes apart
# (NT-370's SPEC: H1 = B + 7,426, A = B + 14,851, H2 = B + 22,277, B' = B + 29,702). H3 = B + 37,128 completes the
# lattice: the next step, B + 44,553, is grid B's next fold.
GRID_B = ["2025-10-17T09:15:00", "2025-11-17T07:48:00", "2025-12-18T06:21:00", "2026-01-18T04:54:00",
          "2026-02-18T03:27:00", "2026-03-21T02:00:00", "2026-04-21T00:33:00", "2026-05-21T23:06:00",
          "2026-06-21T21:39:00"]
OFFSETS = {"B": 0, "H1": 7426, "A": 14851, "H2": 22277, "B'": 29702, "H3": 37128}
TEST_FOLD_START = "2026-07-22T20:12:00"      # fold -1 of every grid: the timed layout's test fold (D-020)
TRAIN, VAL, CAL, OOS, GAP = 43200, 30000, 30000, 14851, 80   # minutes (bars) of the timed layout's blocks; GAP: D-034


def ts(s):
    return dt.datetime.fromisoformat(s)


def binom_sf(y, m, p):
    """P(Bin(m, p) >= y)."""
    return sum(math.comb(m, i) * p ** i * (1 - p) ** (m - i) for i in range(y, m + 1))


def critical_count(m, p0=ALPHA, level=ALPHA):
    """The smallest alarm count y with P(Bin(m, p0) >= y) < level: 'over budget' from y on."""
    for y in range(m + 2):
        if binom_sf(y, m, p0) < level:
            return y
    return None


def cp_upper(y, m, conf=0.95):
    """Two-sided Clopper-Pearson upper end (NT-421's convention: 0 of 11 -> 28.5%)."""
    if y >= m:
        return 1.0
    lo, hi = y / m, 1.0
    target = (1 - conf) / 2
    for _ in range(200):                       # bisection on P(Bin(m, q) <= y) = target
        mid = (lo + hi) / 2
        cdf = 1 - binom_sf(y + 1, m, mid)
        lo, hi = (mid, hi) if cdf > target else (lo, mid)
    return (lo + hi) / 2


def main() -> int:
    runs = json.loads((HERE / "census.json").read_text(encoding="utf-8"))
    used = {}
    for r in runs:
        if r.get("layout_v4") == "binance_timed" and r.get("used_by") and r.get("fold_start"):
            used.setdefault(r["fold_start"], set()).update(r["used_by"])
    stored = {}
    for r in runs:
        if r.get("layout_v4") == "binance_timed" and r.get("fold_start"):
            stored.setdefault(r["fold_start"], 0)
            stored[r["fold_start"]] += 1
    test_oos = ts(TEST_FOLD_START) + dt.timedelta(minutes=TRAIN + VAL + CAL + 3 * GAP)
    print(f"test fold -1 starts {TEST_FOLD_START}; its OOS block starts about {test_oos.isoformat()} "
          f"(blocks {TRAIN}/{VAL}/{CAL}/{OOS} minutes, gaps {GAP})")
    print()
    print("the lattice of fold windows on the Binance timed layout (6 grids x folds -10..-2):")
    fresh = []
    for g, off in OFFSETS.items():
        for i, b in enumerate(GRID_B):
            fold = -10 + i
            start = ts(b) + dt.timedelta(minutes=off)
            key = start.isoformat()
            oos_end = start + dt.timedelta(minutes=TRAIN + VAL + CAL + OOS + 3 * GAP)
            fits = oos_end + dt.timedelta(minutes=GAP) <= test_oos   # D-034: a gap before the test OOS block
            holders = sorted(used.get(key, ()))
            state = ("used by " + ", ".join(holders)) if holders else ("FRESH" if fits else "fresh but its OOS block "
                                                                        "reaches the test fold's: not usable")
            if not holders and fits:
                fresh.append((g, fold, key))
            print(f"  {g:>2}:{fold:>3}  {key}  OOS ends {oos_end.isoformat()}  stored runs {stored.get(key, 0):>2}  "
                  f"{state}")
    unknown = sorted(set(used) - {(ts(b) + dt.timedelta(minutes=o)).isoformat() for b in GRID_B
                                  for o in OFFSETS.values()})
    print(f"used windows off the lattice: {unknown or 'none'}")
    print()
    print(f"fresh usable windows: {len(fresh)}: " + ", ".join(f"{g}:{f}" for g, f, _ in fresh))
    print()
    print("the budget test per layout and detector: over budget when P(Bin(m, 0.05) >= y) < 0.05")
    print("  m  over budget from y  P at that y  power at a true rate of 10% / 20% / 30% / 50%  CP95 upper end of 0/m")
    for m in (6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 30, 59, 72):
        c = critical_count(m)
        pw = [binom_sf(c, m, q) for q in (0.10, 0.20, 0.30, 0.50)]
        print(f"  {m:>2}  {c:>3}  {binom_sf(c, m, ALPHA):.4f}  " + " / ".join(f"{p:.3f}" for p in pw)
              + f"  {cp_upper(0, m):.3f}")
    print("  (a one-sided 95% bound of 5% with 0 alarms needs 0.95^m <= 0.05: m >= "
          f"{math.ceil(math.log(0.05) / math.log(0.95))})")
    print()
    walls = {"NT-370 reference": [], "NT-370 binance": [], "NT-421 held-out binance": []}
    with open(ROOT / "runs/experiments/monitor_oos_v1/cells_wall.tsv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["status"] != "done":
                continue
            kind = "NT-370 reference" if "_ref_" in row["scenario"] else "NT-370 binance"
            walls[kind].append(float(row["wall_s"]))
    rep = (ROOT / "runs/experiments/monitor_v6/REPORT.md").read_text(encoding="utf-8")
    for m in re.finditer(r"^\| \d+ \| H\d+:[^|]+\| [^|]+\| [^|]+\| done \| (\d+) \|", rep, re.M):
        walls["NT-421 held-out binance"].append(float(m.group(1)))
    print("stored cell walls (s), all in the machine's slow regime (NT-415):")
    for k, v in walls.items():
        if v:
            print(f"  {k}: n {len(v)}, min {min(v):.0f}, median {statistics.median(v):.0f}, max {max(v):.0f}")
    ref_med = statistics.median(walls["NT-370 reference"])
    bt_med = statistics.median(walls["NT-421 held-out binance"])
    bt_max = max(walls["NT-421 held-out binance"])
    ref_max = max(walls["NT-370 reference"])
    print()
    for n_bt, n_ref in ((len(fresh), 12), (len(fresh), 9), (len(fresh), 6), (min(len(fresh), 10), 9)):
        med = n_bt * bt_med + n_ref * ref_med
        hi = n_bt * bt_max + n_ref * ref_max
        print(f"  {n_bt} Binance cells + {n_ref} reference cells: {med / 3600:.2f} GPU-h at the median walls, "
              f"{hi / 3600:.2f} at the longest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
