"""NT-326 repair round 2: which (term, group) series drive the margin selection of a derivation, and by how much.

For every series of the calibration (the shares of one (term, group) over its draws, configurations grouped into
measured models as derive() groups them), the factor by which each held-out draw lies outside the bounds of the other
draws, leaving its seed out and leaving its model out; prints the series that need more than each grid margin, worst
first, with the draw (model labels, seed) that needs it.

    PYTHONPATH=<worktree>/src python margin_diag.py <worktree> <calibration dir>
"""
import json
import sys
from pathlib import Path

WT, CAL = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(WT / "scripts"))
import calibrate_preflight as cp  # noqa: E402
from neural_trade.training import preflight_maths as pm  # noqa: E402

index, seeds, runs, failed = cp._load(CAL)
model_of = cp._model_groups(runs)
labels = {}
for key, m in model_of.items():
    labels.setdefault(m, []).append(index[key][0])
series = {}
for (key, k), r in runs.items():
    g, cfg = r["gradient"], r["_cfg"]
    for term in g["values"]:
        if pm.exemption(g, term, cp.EXEMPT_WHEN_ZERO) is not None:
            continue
        for grp, rec in g["terms"].get(term, {}).items():
            if pm.declared_zero(cfg, term, grp, cp.DECLARED_ZERO) or rec["norm"] == 0.0:
                continue
            series.setdefault((term, grp), []).append((model_of[key], k, rec["share"]))
need = []
for (term, grp), xs in sorted(series.items()):
    if len(xs) < cp.MIN_DRAWS:
        continue
    for split, name in ((1, "seed"), (0, "model")):
        for held in {x[split] for x in xs}:
            train = [x[2] for x in xs if x[split] != held]
            if len(train) < cp.MIN_DRAWS:
                continue
            lo, hi = min(train), max(train)
            for x in xs:
                if x[split] != held:
                    continue
                up = x[2] / hi if x[2] > hi else 1.0
                down = lo / x[2] if 0 < x[2] < lo else 1.0
                if up > 1.0:
                    need.append((up, "upper", term, grp, name, x))
                if down > 1.0:
                    need.append((down, "lower", term, grp, name, x))
need.sort(reverse=True)
print(f"{len(runs)} draws, {len(series)} series, {len(set(model_of.values()))} models")
for side in ("upper", "lower"):
    rows = [n for n in need if n[1] == side]
    print(f"\n{side}: held-out draws outside the others' range by more than x3 (worst first)")
    seen = set()
    for f, _, term, grp, name, (model, k, share) in rows:
        if f <= 3.0:
            break
        tag = (term, grp, model, k)
        if tag in seen:
            continue
        seen.add(tag)
        print(f"  x{f:7.2f}  {term}/{grp}  leave-one-{name} out  share {share:.4g}  draw k={k}  model "
              f"{labels[model][0][:90]} (+{len(labels[model]) - 1})")
