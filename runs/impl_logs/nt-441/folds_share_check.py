"""NT-437 (2): the share of training bars two judgement folds have in common, and the seeds the folds reuse, from the
compared runs' recorded training blocks (meta.json "blocks"."train"), against what D-090 states:

- capacity_v1 (the comparison capacity_v1_gru_small_vs_control): "capacity_v1's five training blocks are nested,
  all starting on 2022-11-22";
- funnel_night_v1's stage 3 (scenario funnel_night_v1_confirm, hygiene against control, folds -10..-6, seeds 0-2;
  no compare spec exists for it, so this one is built here with a metric the cells record): "Its fold starts are
  44,553 minutes apart and its training blocks 43,200 minutes long, so they share no bar; the three seeds are
  shared."

Each share is also recomputed here by hand from the block timestamps: shared bars / sqrt(bars x bars). Reads the run
files of the checkout given; the registration sidecars go to the scratch folder.

    PYTHONPATH=<worktree>/src python runs/impl_logs/nt-441/folds_share_check.py <checkout> <scratch>
"""
from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path


def by_hand(blocks):
    """{(f, g): share} from [{"fold", "first", "last"}] at 1-minute bars, independently of the comparator."""
    t = {b["fold"]: (datetime.fromisoformat(b["first"]), datetime.fromisoformat(b["last"])) for b in blocks}
    n = {f: int((b - a).total_seconds() // 60) + 1 for f, (a, b) in t.items()}
    out = {}
    folds = sorted(t)
    for i, f in enumerate(folds):
        for g in folds[i + 1:]:
            lo, hi = max(t[f][0], t[g][0]), min(t[f][1], t[g][1])
            shared = int((hi - lo).total_seconds() // 60) + 1 if hi >= lo else 0
            out[(f, g)] = shared / math.sqrt(n[f] * n[g])
    return out


def show(name, res):
    sh = res.share
    print(f"\n## {name}: verdict {res.verdict}; {len(res.fold_rows)} folds, {len(res.pairs)} pairs")
    for side in ("A", "B"):
        x = sh[side]
        if x["mean"] is None:
            print(f"  {side}: not recorded: {x['not_recorded']}")
            continue
        print(f"  {side}: mean {x['mean']:.4f}, max {x['max']:.4f}")
        for b in x["blocks"]:
            print(f"    fold {b['fold']:>4}: {b['first']} .. {b['last']}  ({b['bars']} bars)")
    print(f"  same blocks on A and B: {sh['same_blocks']}")
    hand = by_hand(sh["A"]["blocks"]) if sh["A"]["blocks"] else {}
    worst = 0.0
    print("  pairs (A): folds, shared bars, bars, share, share of the smaller, by hand")
    for p in sh["pairs"]:
        a = p["A"]
        h = hand.get(tuple(p["folds"]))
        worst = max(worst, abs(h - a["share"])) if h is not None else worst
        print(f"    {p['folds']}: {a['shared_bars']:>6} {a['bars']}  {a['share']:.4f}  {a['share_of_smaller']:.4f}  "
              f"{h:.4f}")
    print(f"  largest difference from the hand computation: {worst:.2e}")
    print(f"  seeds by fold: {[(x['fold'], x['seeds']) for x in sh['seeds_by_fold']]}; reused: {sh['seeds_reused']}")
    firsts = [datetime.fromisoformat(b["first"]) for b in sh["A"]["blocks"] or []]
    gaps = [int((b - a).total_seconds() // 60) for a, b in zip(firsts, firsts[1:])]
    print(f"  minutes between consecutive fold starts: {gaps}")
    for b in res.break_even:
        rho = "n/a" if b["rho"] is None else f"{b['rho']:.4f}"
        print(f"  break-even {b['verdict_of']} {b['metric']} {b['verdict']}: {rho}, fragile {b['fragile']}")


def main(checkout: str, scratch: str) -> int:
    checkout, scratch = Path(checkout).resolve(), Path(scratch).resolve()
    import neural_trade.experiments.comparator as C

    C._registration_path = lambda spec: scratch / "folds_share" / spec.name / "registration.json"
    os.chdir(checkout)
    doc = json.loads(Path("runs/compares/capacity_v1_gru_small/result.json").read_text(encoding="utf-8"))
    spec = C.CompareSpec.from_dict(doc["spec"])
    spec.registered_utc_effective = doc["registration"]["effective"]
    spec.registered_utc_source = doc["registration"]["source"]
    show("capacity_v1_gru_small_vs_control (nested blocks)", C.compare(spec))

    funnel = C.CompareSpec.from_dict(dict(
        name="nt441_funnel_stage3_share", scenario_a="funnel_night_v1_confirm", scenario_b="funnel_night_v1_confirm",
        configuration_a="hygiene", configuration_b="control", metric="h1/variance/corr_var_err2_spearman",
        min_effect=0.02, judgment_folds=[-10, -9, -8, -7, -6], registered_utc="2020-01-01T00:00:00Z", root="runs"))
    show("funnel_night_v1 stage 3 (funnel_night_v1_confirm, hygiene vs control; the metric is only a carrier here)",
         C.compare(funnel))
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
