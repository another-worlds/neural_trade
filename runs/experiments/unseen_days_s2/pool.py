"""unseen_days_s2, beside the tests and exploratory: the same differences on the 14 blocks seen all night, on the unseen ones, and on all of them.
python pool.py -> out/pool.json. ``deep`` is seed 0 here, because the seen blocks have only that seed under the new stop rule."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student
from scipy.stats import ttest_ind

HERE = Path(__file__).resolve().parent
B = json.load(open(HERE / "out/report.json"))["blocks"]
E = json.load(open(HERE.parent / "deep_history_s1/out/extra.json", encoding="utf-8"))
G, D, S = [k for k in B if k[0] == "G"], E["direction"], E["size"]
new = lambda k, a: float(np.mean(B[k]["auc"][a]))  # noqa: E731


def ci(d):
    d = np.array(d)
    h = student.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return dict(n=len(d), mean=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h), up=int((d > 0).sum()))


P = {}
for lab, a, b, old_a, old_b, on in (("both - net", "both", "net", "both", "default network", G), ("refit - net", "refit", "net", "refit", "default network", G), ("layout - net", "layout", "net", "layout", "default network", G),
                                    ("deep, seed 0 - net", "deep s0", "net", "pre_dirS_net_s0", "default network", G), ("years, linear - net", "years, linear", "net", "pre_dirS_lin", "default network", G),
                                    ("both - refit", "both", "refit", "both", "refit", list(B))):
    P[lab] = [new(k, a) - new(k, b) for k in on], [v[old_a] - v[old_b] for v in D.values()]
P["size: mixer - net with one scale"] = [B[k]["size"]["size"][1] - B[k]["size"]["net"][1] for k in G], [v["pretrained mixer"] - v["network, one scale"] for v in S.values()]
P["size: one scale - net as served"] = [B[k]["size"]["net"][1] - B[k]["size"]["net as served"][1] for k in G], [v["network, one scale"] - v["network as served"] for v in S.values()]
out = {}
for k, (x, y) in P.items():
    r = out[k] = dict(unseen=ci(x), seen=ci(y), all=ci(x + y), p_same=float(ttest_ind(x, y, equal_var=False).pvalue))
    f = lambda q: f"{q['mean']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] {q['up']}/{q['n']}"  # noqa: E731
    print(f"{k:34s} unseen {f(r['unseen'])}   seen {f(r['seen'])}   all {f(r['all'])}   p that both sets have one mean {r['p_same']:.2f}")
json.dump(out, open(HERE / "out/pool.json", "w"), indent=1)
