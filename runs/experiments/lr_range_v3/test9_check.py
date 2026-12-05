"""lr_range_v3, the lead's option (b) for test 9 (NT-404 point 2, NT-414): compare test 9's re-run on NT-414's code with
the stored test 9, by the lead's brief of 2026-12-05:

1. the curve bit-identical in every column except the wall times ``seconds`` and ``eval_seconds`` (recorded text:
   Python's shortest round-trip float text, so equal text is equal bits);
2. the group summaries equal except ``seconds``, ``sec_per_step``, ``sec_per_eval`` and the frozen record
   (``frozen_check``, ``frozen_group_unchanged``); for the main sweep also except ``status`` and ``band``, which the
   fix is meant to change;
3. the main sweep reads ``ok``, ``k_min`` 76, lower edge ``lr_76 / 10`` (6.310e-4, step 76), upper censored at 1/3;
4. the main sweep's frozen record: ``unchanged`` true, ``non_trainable_changed`` empty, ``metric_variables_changed``
   naming the guard's counter (``nonfinite_grad_steps``) only;
5. the indicator sweep equal to the stored one (its frozen record too, apart from the keys NT-414 added);
6. the top level equal: ``identity``, ``layout``, ``configured``, ``sweep``, ``spec``, ``spec_sha256``, ``seed``.

    python runs/experiments/lr_range_v3/test9_check.py <stored test 9 dir> <re-run dir> [--out test9_check.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

WALL_CURVE = {"seconds", "eval_seconds"}
WALL_GROUP = {"seconds", "sec_per_step", "sec_per_eval"}
FROZEN = {"frozen_check", "frozen_group_unchanged"}
TOP_KEYS = ("identity", "layout", "configured", "sweep", "spec", "spec_sha256", "calibrated", "seed")
NEW_FROZEN_KEYS = {"n_metric_variables", "metric_variables", "metric_variables_changed"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    old, new = Path(args.old), Path(args.new)
    problems, notes = [], []
    with open(old / "lr_range_curve.csv", encoding="utf-8") as f:
        ro = list(csv.DictReader(f))
    with open(new / "lr_range_curve.csv", encoding="utf-8") as f:
        rn = list(csv.DictReader(f))
    if len(ro) != len(rn):
        problems.append(f"curve rows {len(ro)} != {len(rn)}")
    cols = [c for c in (ro[0].keys() if ro else []) if c not in WALL_CURVE]
    if ro and set(ro[0].keys()) != set(rn[0].keys()):
        problems.append(f"curve columns differ: {sorted(set(ro[0]) ^ set(rn[0]))}")
    curve_diffs = [(x["group"], x["step"], c, x[c], y[c]) for x, y in zip(ro, rn) for c in cols if x[c] != y[c]]
    for d in curve_diffs[:20]:
        problems.append(f"curve {d[0]} step {d[1]} {d[2]}: {d[3]} != {d[4]}")
    so = json.loads((old / "lr_range.json").read_text(encoding="utf-8"))
    sn = json.loads((new / "lr_range.json").read_text(encoding="utf-8"))
    for k in TOP_KEYS:
        if so.get(k) != sn.get(k):
            problems.append(f"top-level {k}: {so.get(k)!r} != {sn.get(k)!r}")
    for g in ("main", "indicator"):
        go, gn = so["groups"][g], sn["groups"][g]
        skip = WALL_GROUP | FROZEN | ({"status", "band"} if g == "main" else set())
        for k in sorted((set(go) | set(gn)) - skip):
            if go.get(k, "<missing>") != gn.get(k, "<missing>"):
                problems.append(f"{g}.{k}: {go.get(k, '<missing>')!r} != {gn.get(k, '<missing>')!r}")
        fo, fn = go.get("frozen_check") or {}, gn.get("frozen_check") or {}
        for k in sorted(set(fo) - NEW_FROZEN_KEYS - {"non_trainable_unchanged", "non_trainable_changed", "unchanged"}):
            if fo.get(k) != fn.get(k):
                problems.append(f"{g}.frozen_check.{k}: {fo.get(k)!r} != {fn.get(k)!r}")
        notes.append(f"{g} frozen record, new: " + json.dumps({k: fn.get(k) for k in (
            "group", "unchanged", "n_variables", "n_changed", "max_abs_change", "non_trainable_unchanged",
            "n_non_trainable", "non_trainable_changed", "n_metric_variables", "metric_variables",
            "metric_variables_changed")}))
        if g == "indicator":
            for k in ("status", "band", "frozen_group_unchanged"):
                if go.get(k) != gn.get(k):
                    problems.append(f"indicator.{k}: {go.get(k)!r} != {gn.get(k)!r}")
            if fn.get("metric_variables_changed"):
                problems.append(f"indicator sweep: metric variables changed {fn.get('metric_variables_changed')}")
    m = sn["groups"]["main"]
    band = m.get("band") or {}
    lr76 = 1e-6 * 10.0 ** (76 / 20)
    expect = {"status": (m.get("status"), "ok"), "k_min": (m.get("k_min"), 76),
              "band.lower": (band.get("lower"), lr76 / 10.0), "band.lower_k": (band.get("lower_k"), 76),
              "band.upper": (band.get("upper"), 1.0 / 3.0), "band.upper_censored": (band.get("upper_censored"), True),
              "k_diverge": (m.get("k_diverge"), None), "frozen_group_unchanged": (m.get("frozen_group_unchanged"), True)}
    for k, (got, want) in expect.items():
        if got != want:
            problems.append(f"main {k}: {got!r}, expected {want!r}")
    fc = m.get("frozen_check") or {}
    if fc.get("unchanged") is not True:
        problems.append(f"main frozen_check.unchanged {fc.get('unchanged')!r}")
    if fc.get("non_trainable_changed"):
        problems.append(f"main frozen_check.non_trainable_changed {fc.get('non_trainable_changed')!r}")
    mvc = fc.get("metric_variables_changed") or []
    if len(mvc) != 1 or not str(mvc[0]).startswith("nonfinite_grad_steps/"):
        problems.append(f"main frozen_check.metric_variables_changed {mvc!r}: expected the guard counter only")
    res = {"old": old.as_posix(), "new": new.as_posix(), "curve_rows": [len(ro), len(rn)],
           "curve_columns_compared": cols, "curve_differences": len(curve_diffs), "problems": problems, "notes": notes,
           "new_main": {k: m.get(k) for k in ("status", "k_min", "lr_at_min", "k_diverge", "descent", "rebound",
                                              "band", "frozen_group_unchanged")},
           "old_main": {k: so["groups"]["main"].get(k) for k in ("status", "k_min", "band", "frozen_group_unchanged")},
           "pass": not problems}
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"curve rows {len(ro)} / {len(rn)}; columns compared {len(cols)}; curve differences {len(curve_diffs)}")
    for n in notes:
        print(n)
    print("new main:", res["new_main"])
    print("old main:", res["old_main"])
    print("PROBLEMS", len(problems))
    for p in problems:
        print("  ", p)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
