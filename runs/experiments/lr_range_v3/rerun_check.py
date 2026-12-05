"""lr_range_v3 SPEC section 7, step 4: is the deterministic re-run of test 1 bit-identical to test 1?

Compares two run directories:

- ``lr_range_curve.csv``: every column except the wall times ``seconds`` and ``eval_seconds``, as recorded text. The
  curve is written with Python's shortest round-trip float text, so equal text is equal bits;
- ``lr_range.json``: ``identity``, ``layout``, ``configured``, ``sweep``, ``spec_sha256`` and every group summary
  except its wall times ``seconds``, ``sec_per_step`` and ``sec_per_eval`` (RUNBOOK "LR range test"). ``timing``,
  ``run_id`` and the preflight block are not compared (the census was cold in one, warm in the other).

Every difference is listed with both values, so a float32 flip between processes (the kind the base code itself shows,
qa-deep on NT-407) can be told from a real divergence.

    python runs/experiments/lr_range_v3/rerun_check.py <test 1 dir> <re-run dir> [--out rerun_check.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

WALL_CURVE = {"seconds", "eval_seconds"}
WALL_GROUP = {"seconds", "sec_per_step", "sec_per_eval"}
TOP_KEYS = ("identity", "layout", "configured", "sweep", "spec", "spec_sha256", "calibrated", "seed")


def diff(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            diff(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}.{k}", out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif a != b or type(a) is not type(b):
        out.append({"where": path, "a": a, "b": b})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    a, b = Path(args.a), Path(args.b)
    with open(a / "lr_range_curve.csv", encoding="utf-8") as f:
        ra = list(csv.DictReader(f))
    with open(b / "lr_range_curve.csv", encoding="utf-8") as f:
        rb = list(csv.DictReader(f))
    curve_diffs = []
    if len(ra) != len(rb):
        curve_diffs.append({"where": "rows", "a": len(ra), "b": len(rb)})
    cols = [c for c in (ra[0].keys() if ra else []) if c not in WALL_CURVE]
    for i, (x, y) in enumerate(zip(ra, rb)):
        for c in cols:
            if x[c] != y[c]:
                curve_diffs.append({"where": f"{x['group']} step {x['step']} {c}", "a": x[c], "b": y[c]})
    sa = json.loads((a / "lr_range.json").read_text(encoding="utf-8"))
    sb = json.loads((b / "lr_range.json").read_text(encoding="utf-8"))
    summary_diffs = []
    for k in TOP_KEYS:
        diff(sa.get(k), sb.get(k), k, summary_diffs)
    for g in sorted(set(sa["groups"]) | set(sb["groups"])):
        ga = {k: v for k, v in sa["groups"].get(g, {}).items() if k not in WALL_GROUP}
        gb = {k: v for k, v in sb["groups"].get(g, {}).items() if k not in WALL_GROUP}
        diff(ga, gb, f"groups.{g}", summary_diffs)
    res = {"a": a.as_posix(), "b": b.as_posix(), "curve_rows": [len(ra), len(rb)], "curve_columns_compared": cols,
           "curve_differences": curve_diffs, "summary_differences": summary_diffs,
           "identical": not curve_diffs and not summary_diffs}
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"curve rows {len(ra)} / {len(rb)}; columns compared: {len(cols)}; curve differences: {len(curve_diffs)}; "
          f"summary differences: {len(summary_diffs)}; identical: {res['identical']}")
    for d in (curve_diffs + summary_diffs)[:30]:
        print("  ", d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
