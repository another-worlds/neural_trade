"""NT-326 repair round 2: the share bounds of v4's calibration under three margin rules, before the file is committed.

'global': one margin per side for every (term, group) series (derive() as first written: the smallest grid margin at
which the held-out replays of every series block no draw, one grid step above). 'per_term': the same rule applied to
each term's series on their own (a held-out draw of the term is blocked when any of its groups is outside).
'term_upper': per term on the upper side, global on the lower side. For each rule: the margins, every development
out-of-sample case (dev_oos/, seeds k <= 10) judged by ``preflight_maths.judge`` against the derived thresholds with
that rule's share bounds (each case with its own configuration), and the upper bounds the over-weighted terms of the
defect battery must exceed.

    PYTHONPATH=<worktree>/src python margin_variants.py <worktree> <calibration dir> <dev_oos dir>
"""
import copy
import json
import sys
from pathlib import Path

WT, CAL, DEV = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(WT / "scripts"))
import calibrate_preflight as cp  # noqa: E402
from neural_trade.core.config import Config  # noqa: E402
from neural_trade.training import preflight_maths as pm  # noqa: E402

index, seeds, runs, failed = cp._load(CAL)
derived = json.loads((CAL / "thresholds_derived.json").read_text(encoding="utf-8"))["thresholds"]
model_of = cp._model_groups(runs)
hinges = set(derived["gradient"]["hinges"])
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
series = {p: xs for p, xs in series.items() if len(xs) >= cp.MIN_DRAWS}
terms = sorted({t for t, _ in series})


def bounds_of(m_hi, m_lo):
    out = {}
    for (term, grp), xs in sorted(series.items()):
        v = [x for _, _, x in xs]
        lo = 0.0 if term in hinges else cp._sig(min(v) / m_lo[term], "down")
        out.setdefault(term, {})[grp] = [lo, min(1.0, cp._sig(max(v) * m_hi[term], "up"))]
    return out


g_hi, g_hi_c = cp._choose_margin(series, "hi")
g_lo, g_lo_c = cp._choose_margin({p: xs for p, xs in series.items() if p[0] not in hinges}, "lo")
t_hi, t_lo = {}, {}
print(f"{len(runs)} draws, {len(series)} series, {len(set(model_of.values()))} models")
print(f"global: M_hi {g_hi} {g_hi_c}; M_lo {g_lo} {g_lo_c}")
print("per term (blocked draws at each grid margin):")
for t in terms:
    s_t = {p: xs for p, xs in series.items() if p[0] == t}
    t_hi[t], c_hi = cp._choose_margin(s_t, "hi")
    t_lo[t], c_lo = cp._choose_margin(s_t, "lo") if t not in hinges else (None, {})
    print(f"  {t:12s} M_hi {t_hi[t]:5g} {json.dumps(c_hi)}  M_lo {t_lo[t]} {json.dumps(c_lo)}")
rules = {"global": bounds_of({t: g_hi for t in terms}, {t: g_lo for t in terms}),
         "per_term": bounds_of(t_hi, {t: (t_lo[t] or 1.0) for t in terms}),
         "term_upper": bounds_of(t_hi, {t: g_lo for t in terms})}

cases = []
for path in sorted((DEV / "measurements").glob("*.json")):
    r = json.loads(path.read_text(encoding="utf-8"))
    if "gradient" not in r:
        continue
    stem = path.stem.rsplit("_k", 1)[0]
    cfg = Config.from_dict(json.loads((DEV / "cfg" / f"{stem}.json").read_text(encoding="utf-8")))
    cases.append((path.stem, r, cfg))
for name, share in rules.items():
    thr = copy.deepcopy(derived)
    thr["gradient"]["share"] = share
    blocked = []
    for stem, r, cfg in cases:
        viol = [f for f in pm.judge(copy.deepcopy(r), thr, cfg) if f.level == "violation"]
        if viol:
            blocked.append(f"{stem}: " + "; ".join(f"{f.kind} {f.field} {f.detail.get('group', '')} "
                                                   f"{f.detail.get('share', '')} {f.detail.get('bounds', '')}"
                                                   for f in viol))
    print(f"\n{name}: {len(blocked)} of {len(cases)} development cases with a violation")
    for b in blocked:
        print("   ", b)
    print("  upper bounds (head, indicator, trunk): " + "; ".join(
        f"{t} {[share[t][g][1] for g in sorted(share[t])]}" for t in terms))
    print("  lower bounds (head, indicator, trunk): " + "; ".join(
        f"{t} {[share[t][g][0] for g in sorted(share[t])]}" for t in terms if t not in hinges))
