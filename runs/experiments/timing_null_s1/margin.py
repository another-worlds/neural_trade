"""timing_null_s1, N5's margin (after the independent check of 11:59, exploratory): how near the best market without a trend came, and what p would have been with the two other figures that
the same training gave on the real market (REPORT.md, "rounding"). Reads stored files only. python margin.py -> out/net_null_margin.json"""
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent / "out"
L = [[json.loads(a) for a in open(OUT / f"net_null{g}.jsonl")] for g in ("", "_b", "_c", "_d")]
m = np.array([a["moments"] for g in L for a in g])
real = {"this code (the rule's figure)": json.load(open(OUT / "net_null.json"))["real"]["moments"],
        "the stored positions": json.load(open(OUT / "report.json"))["rows"]["prodf"]["all"]["moments_a_year"],
        "the original arithmetic, repeated": float(re.search(r"'moments': ([\d.]+)", open(OUT / "net_null_slow.txt").read()).group(1))}
rows = {}
for k, v in real.items():
    over = int(np.sum(m >= v))
    p = (1 + over) / (1 + len(m))
    rows[k] = dict(moments=v, markets_at_or_above=over, p=p, five_times_p=5 * p)
    print(f"{k:34s} {v:+.2%} a year: {over} of {len(m)} markets at or above it, p {p:.4f}, five times p {5 * p:.3f}")
kw = float(stats.kruskal(*[[a["moments"] for a in g] for g in L]).pvalue)
seeds = [sorted(a["seed"] for a in g) for g in L]
gaps = {g[0]: sorted(set(range(g[0], g[-1] + 1)) - set(g)) for g in seeds}
print(f"the best three markets without a trend: {', '.join(f'{v:+.2%}' for v in np.sort(m)[::-1][:3])}")
print(f"groups of {[len(g) for g in L]} markets, numbers missing inside a group: {gaps}; the groups differ with p {kw:.2f} (Kruskal-Wallis)")
json.dump(dict(rows=rows, best=np.sort(m)[::-1][:5].tolist(), groups=[len(g) for g in L], groups_p=kw), open(OUT / "net_null_margin.json", "w"), indent=1)
