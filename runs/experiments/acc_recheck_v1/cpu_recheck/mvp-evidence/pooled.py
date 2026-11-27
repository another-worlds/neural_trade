"""Pooled sign count: model AUC minus logreg_lags AUC over every done scenario cell (distinct run ids),
by horizon and by OOS period (2023 / 2023-12..2024-03 / 2025 pre-protected / 2025 Binance), and the AUC-0.5
interval per group. Output pooled.txt."""
import csv
import math
import os
from collections import defaultdict

OUT = os.path.dirname(os.path.abspath(__file__))
rows = [r for r in csv.DictReader(open(os.path.join(OUT, "cells.csv"), encoding="utf-8")) if r["status"] == "done"]
seen = set()
uniq = []
for r in rows:
    if r["run_id"] in seen:
        continue
    seen.add(r["run_id"])
    uniq.append(r)


def period(r):
    o = r["oos_first"][:10]
    if r["dataset"].startswith("binance"):
        return "D binance 2025-10/11"
    if o < "2023-06":
        return "A long 2023-01..03"
    if o < "2024-06":
        return "B long 2023-12..2024-03"
    return "C long 2025-06..08 (post-splice; overlaps protected span)"


lines = [f"distinct done cells: {len(uniq)}"]
agg = defaultdict(lambda: [0, 0, []])
for r in uniq:
    for h in ["h0", "h1", "h2"]:
        try:
            a = float(r[f"{h}_auc"])
            b = float(r[f"{h}_logreg_auc"])
        except ValueError:
            continue
        for key in [("ALL", h), (period(r), h)]:
            agg[key][0] += a > b
            agg[key][1] += 1
            agg[key][2].append(a - b)
for key in sorted(agg):
    k, n, d = agg[key]
    m = sum(d) / n
    # sign test p (two-sided) under p=0.5
    from math import comb
    p = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n * 2
    lines.append(f"{key[0]:58s} {key[1]}: model>logreg in {k}/{n} cells, mean diff {m:+.4f}, sign-test p~{min(1,p):.2g}")
lines.append("NOTE: cells within one fold share the block (seeds) and nested folds share training data; the sign test treats cells as independent, so p is optimistic.")
open(os.path.join(OUT, "pooled.txt"), "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))
