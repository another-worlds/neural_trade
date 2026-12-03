"""NT-326 repair round 2, development: what the census batch buys in share bounds.

For each batch_pilot.py file (one configuration, many draws, one batch size): the leave-one-seed-out replay of the share
bounds [min / M, max * M] per (term, group) (hinges: no lower bound), at each margin of the grid, and the width of the
bounds at the margin the v4 rule would pick (the smallest with no blocked draw, one step up). Narrower bounds at the
same false-block rate mean a sharper check.

    python batch_margin.py <b12.json> <b128.json> ...
"""
import json
import math
import sys
from collections import defaultdict

GRID = (1.5, 2.0, 3.0, 5.0, 10.0, 20.0)
HINGES = {"casimir", "vac_overflow", "ife", "vac"}
ZERO_BY_CONSTRUCTION = {("vac_overflow", "head"), ("inter_reg", "trunk"), ("inter_reg", "indicator")}


def loso_blocked(series, m, side):
    blocked = set()
    for xs in series.values():
        for held in {k for k, _ in xs}:
            train = [v for k, v in xs if k != held]
            if len(train) < 5:
                continue
            lo, hi = min(train), max(train)
            for k, v in xs:
                if k == held and ((side == "hi" and v > hi * m) or (side == "lo" and v < lo / m)):
                    blocked.add(k)
    return blocked


for path in sys.argv[1:]:
    rows = json.load(open(path, encoding="utf-8"))
    batch = rows[0]["batch"]
    series = defaultdict(list)
    for r in rows:
        for term, by in r["terms"].items():
            for grp, rec in by.items():
                if (term, grp) not in ZERO_BY_CONSTRUCTION and rec["share"] > 0:
                    series[(term, grp)].append((r["k"], rec["share"]))
    series = {p: xs for p, xs in series.items() if len(xs) >= 6}
    out = []
    for side in ("hi", "lo"):
        s = series if side == "hi" else {p: xs for p, xs in series.items() if p[0] not in HINGES}
        counts = {m: len(loso_blocked(s, m, side)) for m in GRID}
        zero = [m for m in GRID if counts[m] == 0]
        chosen = GRID[min(GRID.index(zero[0]) + 1, len(GRID) - 1)] if zero else GRID[-1]
        out.append((side, counts, chosen))
    m_hi, m_lo = out[0][2], out[1][2]
    widths = []
    for (t, _g), xs in series.items():
        v = [x for _, x in xs]
        lo = 0.0 if t in HINGES else min(v) / m_lo
        hi = min(1.0, max(v) * m_hi)
        widths.append(math.log10(hi / lo) if lo > 0 else float("nan"))
    w = sorted(x for x in widths if math.isfinite(x))
    print(f"batch {batch} ({len(rows)} draws): upper blocked by M {out[0][1]} -> M_hi {m_hi}; lower blocked "
          f"{out[1][1]} -> M_lo {m_lo}; bound width (decades, non-hinge pairs) median {w[len(w) // 2]:.2f}, "
          f"max {w[-1]:.2f}")
