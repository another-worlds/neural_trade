"""The lead's recomputation of the averages of memory_s1 and of ind_skip_s2's "other days", from the stored per-block scores
(own bootstrap: runs of 12 neighbouring blocks, drawn with replacement). It does not check how the inputs were built."""
import json, sys
import numpy as np
from scipy import stats
b = json.load(open("runs/experiments/memory_s1/out/blocks.json", encoding="utf-8"))
l = json.load(open("runs/experiments/ind_skip_s2/out/later.json", encoding="utf-8"))
bit = [x for x in b if x["market"] != "bin"]; bn = [x for x in b if x["market"] == "bin"]
print("blocks:", len(bit), "Bitstamp,", len(bn), "Binance; keys:", [k for k in bit[0]][:4], bit[0]["block"], bit[-1]["block"])
fr = json.load(open("runs/experiments/freshness_s1/out/blocks.json", encoding="utf-8")) if len(sys.argv) > 1 else None
rng = np.random.default_rng(7)
def boot(d, level, run=12, n=20000):
    d = np.asarray(d); m = len(d); k = int(np.ceil(m / run))
    st = rng.integers(0, m - run + 1, (n, k))
    idx = (st[:, :, None] + np.arange(run)).reshape(n, -1)[:, :m]
    q = (1 - level) / 2; v = d[idx].mean(1)
    return d.mean(), np.quantile(v, q), np.quantile(v, 1 - q), int((d > 0).sum()), m
def tci(d):
    d = np.asarray(d); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); return d.mean(), d.mean() - h, d.mean() + h, int((d > 0).sum()), len(d)
def f(t): return "%+.4f [%+.4f, %+.4f], up on %d of %d" % t
A = lambda x, k, mv=0: np.mean(x[k][mv])
since21 = bit[-160:]; since23 = bit[-74:]
for name, a, c in (("H1  M - W", "M", "W"), ("H2  L240 - M", "L240", "M"), ("H3  R12 - R8", "R12", "R8")):
    print(name, "| today", f(boot([A(x, a) - A(x, c) for x in since21], .983)), "| later", f(boot([A(x, a, 1) - A(x, c, 1) for x in since21], .983)))
for name, a, c in (("W - R8", "W", "R8"), ("M - W", "M", "W"), ("M - R8", "M", "R8"), ("L1440 - R8", "L1440", "R8")):
    print(name, "| 261:", f(boot([A(x, a) - A(x, c) for x in bit], .95)))
    print("    | since 2021:", f(boot([A(x, a) - A(x, c) for x in since21], .95)))
    print("    | since June 2023:", f(boot([A(x, a) - A(x, c) for x in since23], .95)))
    print("    | 23 Binance (t):", f(tci([A(x, a) - A(x, c) for x in bn])))
chosen = [x for x in l if x["market"] == "bin"]
print("Binance blocks of later.json:", [x["block"] for x in chosen])
print("agreement W-R8 of the two files:", max(abs((A(x, "W") - A(x, "R8")) - (y["indicators, learned on today, scored on today"] - y["start, learned on today, scored on today"])) for x, y in zip(b, l)))
nine = [x for x in bn if x["block"][0] == "G"]; own = [x for x in bn if x["block"][0] != "G"]
for name, a in (("W - R8", "W"), ("M - R8", "M")):
    print(name, "| nine other Binance blocks (t):", f(tci([A(x, a) - A(x, "R8") for x in nine])), "| the later move:", f(tci([A(x, a, 1) - A(x, "R8", 1) for x in nine])))
    print("    | the 14 blocks of the choice (t):", f(tci([A(x, a) - A(x, "R8") for x in own])))
