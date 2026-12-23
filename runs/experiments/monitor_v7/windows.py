"""NT-382: which fold windows each used set covers, and whether the unused candidates sit on fresh windows.

Reads census.json only (metadata: configs and file lists; no metric, no alarm, no overfitting statistic). A window is
one training block: on the Binance timed layout its fold start (FOLD_STARTS[FOLD_INDEX]), on the reference layout
(TimeSeriesSplit over the bundled 30-day file) its fold index. Run:

    python runs/experiments/monitor_v7/windows.py > runs/experiments/monitor_v7/windows_stdout.txt
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def window(r):
    if r.get("layout_v4") == "binance_timed" or r.get("fold_start"):
        return f"timed:{r.get('fold_start')}"
    return f"tscv:{r.get('FOLD_INDEX')}"


def main() -> int:
    runs = json.loads((HERE / "census.json").read_text(encoding="utf-8"))
    used = collections.defaultdict(lambda: collections.Counter())
    for r in runs:
        for u in r.get("used_by") or []:
            used[u][(r.get("layout_v4"), window(r))] += 1
    print("windows of each used set (layout, window): runs")
    for u in sorted(used):
        by_layout = collections.defaultdict(list)
        for (lay, w), n in sorted(used[u].items(), key=lambda kv: str(kv[0])):
            by_layout[lay].append(f"{w} x{n}")
        for lay, ws in by_layout.items():
            print(f"- {u} [{lay}]: {len(ws)} windows: {', '.join(ws)}")
    seen = collections.defaultdict(set)
    for u, c in used.items():
        for (lay, w) in c:
            seen[(lay, w)].add(u)
    print()
    print("unused healthy, not injected candidates: their windows, and which used sets already hold each window")
    groups = collections.defaultdict(list)
    for r in runs:
        if r.get("used_by") or not r.get("healthy") or r.get("injected"):
            continue
        scen = r.get("scenario") or r.get("rel", "").split("/")[0]
        arm = r.get("rel", "").rsplit("/", 1)[-1]
        # the arm is the cell key between the hash and the fold: <stamp>-<sha>-<hash8>-<arm>__f-<fold>__s<seed>-<6hex>
        parts = arm.split("-")
        arm_key = arm
        if len(parts) >= 4 and "__f" in arm:
            arm_key = "-".join(parts[3:]).split("__f")[0]
        groups[(r.get("layout_v4"), scen, arm_key)].append(r)
    for key in sorted(groups, key=str):
        rs = groups[key]
        ws = collections.Counter(window(r) for r in rs)
        print(f"- layout {key[0]}, scenario {key[1]}, arm {key[2]}: {len(rs)} runs on {len(ws)} windows")
        for w, n in sorted(ws.items()):
            holders = sorted(seen.get((key[0], w), ()))
            print(f"    {w} x{n}: {'FRESH' if not holders else 'held by ' + ', '.join(holders)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
