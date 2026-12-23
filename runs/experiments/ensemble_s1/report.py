"""ensemble_s1: the rules of SPEC.md on out/scores.json -> out/report.{json,txt}."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "out/scores.json"))
ALL, G, B = list(R), [k for k in R if k[0] == "G"], [k for k in R if k[0] == "B"]
J, TRAIN = {"10": 0, "15": 1, "20": 2}, 43200


def ci(x):
    x = np.asarray(x, float)
    h = float(student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return dict(mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), sd=float(x.std(ddof=1)), up=int((x > 0).sum()), n=len(x), per_block=[round(float(v), 5) for v in x])


pick = lambda v, h: float(np.mean(v)) if h == "all" else v[J[h]]  # noqa: E731
single = lambda k, m, h, fam="today": float(np.mean([pick(s[m], h) for s in R[k][fam]["single"]]))  # noqa: E731
gain = lambda k, m, h, fam="today": pick(R[k][fam]["average"][m], h) - single(k, m, h, fam)  # noqa: E731
pair = lambda k, m, h, fam="today": float(np.mean([pick(p[m], h) for p in R[k][fam]["pairs"]])) - single(k, m, h, fam)  # noqa: E731
HZ, T = ("15", "10", "20", "all"), {}
for m, w in (("auc", "direction, AUC"), ("crpss", "size, CRPSS")):
    T[f"{w}: average - single"] = {h: ci([gain(k, m, h) for k in ALL]) for h in HZ}
    T[f"{w}: average - single, nine blocks of two seeds"] = {h: ci([gain(k, m, h) for k in G]) for h in ("15", "all")}
    T[f"{w}: average - single, five blocks of three seeds"] = {h: ci([gain(k, m, h) for k in B]) for h in ("15", "all")}
    T[f"{w}: two of the three seeds - single, the same five"] = {h: ci([pair(k, m, h) for k in B]) for h in ("15", "all")}
    T[f"{w}: the network before D-073, three seeds - single, the same five"] = {h: ci([gain(k, m, h, "before D-073") for k in B]) for h in ("15", "all")}
T["size, CRPSS: HAR - average"] = {h: ci([pick(R[k]["har"], h) - pick(R[k]["today"]["average"]["crpss"], h) for k in ALL]) for h in HZ}
T["size, CRPSS: HAR - single"] = {h: ci([pick(R[k]["har"], h) - single(k, "crpss", h) for k in ALL]) for h in HZ}
T["direction, AUC: logistic of 19 indicators - average, nine blocks"] = {h: ci([pick(R[k]["indicators"], h) - pick(R[k]["today"]["average"]["auc"], h) for k in G]) for h in ("15", "all")}

e1, e2, e3 = T["direction, AUC: average - single"]["15"], T["size, CRPSS: average - single"]["15"], T["size, CRPSS: HAR - average"]["15"]
passed = dict(E1=e1["mean"] >= .005 and e1["lo"] > 0, E2=e2["mean"] >= .002 and e2["lo"] > 0, E3=e3["lo"] > 0)


def even(c):
    q, n = c["mean"] / (c["mean"] - c["lo"]), c["n"]
    return (q * q - 1) / (q * q + n - 1) if c["lo"] > 0 else None


st = {k: R[k]["start"] for k in ALL}
shared = float(np.mean([max(0, TRAIN - abs(st[a] - st[b])) / TRAIN for i, a in enumerate(ALL) for b in ALL[i + 1:]]))
level = {f"{fam}, {m}": {w: float(np.mean([f(k) for k in S])) for w, f in (("single", lambda k: single(k, m, "15", fam)), ("average", lambda k: R[k][fam]["average"][m][1]))}  # noqa: B023
         for fam, S in (("today", ALL), ("before D-073", B)) for m in ("auc", "crpss")}
alike = {f"{fam}, {n} blocks": [round(float(np.mean([R[k][fam]["alike"][j] for k in S])), 3) for j in range(3)] for fam, S, n in (("today", G, "nine"), ("today", B, "five"), ("before D-073", B, "five"))}
out = dict(passed=passed, break_even=dict(E1=even(e1), E2=even(e2), E3=even(e3)), shared_training_minutes=shared, level=level, seeds_alike_logits=alike, tests=T)
json.dump(out, open(HERE / "out/report.json", "w", encoding="utf-8"), indent=1)
s = lambda c: f"{c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] up {c['up']}/{c['n']}"  # noqa: E731
L = [f"{k}: {'passes' if v else 'fails'}" for k, v in passed.items()]
L += [f"break-even correlations {({k: v if v is None else round(v, 2) for k, v in out['break_even'].items()})}, mean share of common training minutes {shared:.2f}", ""]
L += [f"{k:78} {h:>4} min  {s(c)}" for k, H in T.items() for h, c in H.items()]
L += ["", "level at 15 minutes: " + json.dumps({k: {a: round(b, 4) for a, b in v.items()} for k, v in level.items()}), "rank correlation between two seeds' logits (10, 15, 20 min): " + json.dumps(alike)]
(HERE / "out/report.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("\n".join(L))
