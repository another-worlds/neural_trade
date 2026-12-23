"""ensemble_s1, written after the verdicts, descriptive: how far apart two trainings of one network score (the noise that D-070 was made for), and the four networks on the same five blocks.
python seeds.py -> out/seeds.{json,txt}"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "out/scores.json"))
G, B = [k for k in R if k[0] == "G"], [k for k in R if k[0] == "B"]
get = lambda k, fam, m, h: np.array([np.mean(s[m]) if h == "all" else s[m][1] for s in R[k][fam]["single"]])  # noqa: E731


def noise(S, fam, m, h):
    """Pooled sd of a score between seeds of one block, with its 95% interval, and the sd between blocks of the block's mean."""
    v = [get(k, fam, m, h) for k in S]
    ss, df = sum(float(((x - x.mean()) ** 2).sum()) for x in v), sum(len(x) - 1 for x in v)
    return dict(sd=(ss / df) ** .5, lo=(ss / chi2.ppf(.975, df)) ** .5, hi=(ss / chi2.ppf(.025, df)) ** .5, df=df, between_blocks=float(np.std([x.mean() for x in v], ddof=1)))


out = {f"{m}, {h}": {n: noise(S, fam, m, h) for n, S, fam in (("today, 14 blocks", G + B, "today"), ("today, five blocks", B, "today"), ("before D-073, five blocks", B, "before D-073"))}
       for m in ("auc", "crpss") for h in ("15", "all")}
same = {m: {f"{fam}, {w}": float(np.mean([get(k, fam, m, "15").mean() if w == "one training" else R[k][fam]["average"][m][1] for k in B])) for fam in ("before D-073", "today") for w in ("one training", "three averaged")}
        for m in ("auc", "crpss")}
json.dump(dict(noise=out, same_five_blocks_15_min=same), open(HERE / "out/seeds.json", "w"), indent=1)
L = ["sd of a score between trainings of one block (pooled), 95% interval; sd between blocks"]
L += [f"{k:12} {n:28} {v['sd']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}], df {v['df']}; {v['between_blocks']:.4f}" for k, r in out.items() for n, v in r.items()]
L += ["", "the same five blocks, 15 minutes: " + json.dumps({m: {k: round(v, 4) for k, v in r.items()} for m, r in same.items()})]
(HERE / "out/seeds.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("\n".join(L))
