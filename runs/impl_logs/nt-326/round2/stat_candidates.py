"""NT-326 repair round 2: which share statistic is robust to the initialisation draw?

Reads stored gradient-census measurements (per term, per group: the gradient norm) and, for each candidate statistic
and each (term, group), reports its draw-to-draw spread (log10 of max/min, and of the 2.5-97.5% range) and a
leave-one-configuration-out (LOCO) false-block count: bounds [min / M, max * M] from the other configurations' draws,
applied to the held-out configuration's draws, for several margins M. No new measurement; the statistics are all
functions of the stored norms.

Candidates (n_k the norm of term k in the group, over the terms with a non-zero value):
  share      n_k / sum_j n_j                         (v1-v3)
  share_xnll n_k / sum_{j != nll} n_j; nll itself: n_nll / sum_{j != nll} n_j
  rel_med    n_k / median_j n_j
  rel_gmean  n_k / geometric mean_j n_j
  odds       n_k / sum_{j != k} n_j
  abs        n_k                                      (no normalisation)

    python runs/impl_logs/nt-326/round2/stat_candidates.py <calibration dir> <out.json> [--exempt casimir,...]
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])
GROUPS = ("trunk", "head", "indicator")
MARGINS = (1.5, 2.0, 3.0, 5.0, 10.0)
#: the (term, group) pairs a rule never bounds: exact zeros by construction (declared zero), read from the measurement
ZERO_BY_CONSTRUCTION = {("vac_overflow", "head"), ("inter_reg", "trunk"), ("inter_reg", "indicator")}


def stats_of(norms):
    """norms: {term: n} of one group (terms with a non-zero value) -> {candidate: {term: value}}."""
    terms = [t for t, n in norms.items() if n > 0]
    if not terms:
        return {}
    v = np.array([norms[t] for t in terms], dtype=float)
    tot = v.sum()
    xnll = tot - norms.get("nll", 0.0)
    med = float(np.median(v))
    gmean = float(np.exp(np.mean(np.log(v))))
    out = defaultdict(dict)
    for t, n in zip(terms, v):
        out["share"][t] = n / tot
        out["share_xnll"][t] = n / xnll if xnll > 0 else float("nan")
        out["rel_med"][t] = n / med
        out["rel_gmean"][t] = n / gmean
        out["odds"][t] = n / (tot - n) if tot > n else float("inf")
        out["abs"][t] = n
    return out


def load(src):
    index = json.loads((src / "configs.json").read_text(encoding="utf-8"))
    rows = []
    for key in index:
        for p in sorted((src / "measurements").glob(f"{key}_d*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            if "error" in r or "gradient" not in r:
                continue
            g = r["gradient"]
            for grp in GROUPS:
                norms = {t: rec[grp]["norm"] for t, rec in g["terms"].items() if grp in rec}
                norms = {t: n for t, n in norms.items() if (t, grp) not in ZERO_BY_CONSTRUCTION}
                for cand, vals in stats_of(norms).items():
                    for t, x in vals.items():
                        rows.append((key, p.stem, grp, cand, t, float(x)))
    return index, rows


index, rows = load(SRC)
by = defaultdict(list)          # (cand, term, grp) -> [(key, draw, x)]
for key, draw, grp, cand, t, x in rows:
    by[(cand, t, grp)].append((key, draw, x))
report = {"source": SRC.as_posix(), "n_rows": len(rows), "spread": {}, "loco": {}}
cands = ("share", "share_xnll", "rel_med", "rel_gmean", "odds", "abs")
summary = {c: {"median_spread_decades": None, "max_spread_decades": None, "loco_false_blocks": {}} for c in cands}
for cand in cands:
    spreads = []
    loco = {m: 0 for m in MARGINS}
    n_draws_judged = defaultdict(set)
    for (c, t, grp), xs in by.items():
        if c != cand or len(xs) < 5:
            continue
        vals = np.array([x for _, _, x in xs if x > 0 and math.isfinite(x)])
        if len(vals) < 5:
            continue
        sp = math.log10(vals.max() / vals.min())
        sp95 = math.log10(np.quantile(vals, 0.975) / np.quantile(vals, 0.025))
        report["spread"][f"{cand}:{t}:{grp}"] = {"n": int(len(vals)), "decades_max_min": round(sp, 3),
                                                 "decades_95": round(sp95, 3)}
        spreads.append(sp)
        # LOCO: bounds from the other configurations, applied to the held-out one's draws
        keys = sorted({k for k, _, _ in xs})
        for held in keys:
            train = [x for k, _, x in xs if k != held and x > 0 and math.isfinite(x)]
            test = [(d, x) for k, d, x in xs if k == held]
            if len(train) < 5:
                continue
            lo, hi = min(train), max(train)
            for m in MARGINS:
                for d, x in test:
                    if not (lo / m <= x <= hi * m):
                        loco[m] += 1
                        n_draws_judged[m].add(d)
    summary[cand]["median_spread_decades"] = round(float(np.median(spreads)), 3) if spreads else None
    summary[cand]["max_spread_decades"] = round(float(np.max(spreads)), 3) if spreads else None
    summary[cand]["loco_false_blocks"] = {str(m): {"pair_violations": loco[m], "draws_blocked": len(n_draws_judged[m])}
                                          for m in MARGINS}
report["summary"] = summary
n_draws = len({(k, d) for k, d, *_ in rows})
report["n_draws"] = n_draws
OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
print(f"{n_draws} draws, {len(index)} configurations ({SRC.name})")
print(f"{'statistic':12s} {'median spread':>14s} {'max spread':>11s}  LOCO draws blocked at M = " + " / ".join(map(str, MARGINS)))
for cand in cands:
    s = summary[cand]
    lb = " / ".join(str(s["loco_false_blocks"][str(m)]["draws_blocked"]) for m in MARGINS)
    print(f"{cand:12s} {s['median_spread_decades']:>14} {s['max_spread_decades']:>11}  {lb}")
worst = sorted(((v["decades_max_min"], k) for k, v in report["spread"].items() if k.startswith("share_xnll:")), reverse=True)[:8]
print("widest share_xnll pairs:", worst)
worst = sorted(((v["decades_max_min"], k) for k, v in report["spread"].items() if k.startswith("share:")), reverse=True)[:8]
print("widest share pairs:", worst)
