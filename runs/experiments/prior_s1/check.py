"""prior_s1 and one_indicator_s1 read a second time with other code: RSI by a recursive filter, its own AUC, the network from its stored forecasts. Then, without a rule: the split by set of blocks and by year,
neighbouring blocks drawn together, horizons, what the calls earn, how much the choice of the period matters. python check.py -> prints, out/check.txt"""
import glob
import json
import os
os.environ["OMP_NUM_THREADS"] = "2"
from concurrent.futures import ProcessPoolExecutor
from importlib import util
from pathlib import Path

import numpy as np  # noqa: E402
from scipy.signal import lfilter  # noqa: E402
from scipy.stats import rankdata, t as student  # noqa: E402

E = Path(__file__).resolve().parents[1]
MAIN = "D:/Разобрать/nt/neural_trade/runs/scenarios/funnel_night_v1_"
CELLS = {"A": MAIN + "screen/*-hygiene__f{}__s*", "B": MAIN + "confirm/*-hygiene__f{}__s*", "G": "D:/Разобрать/nt/nt_exp_333/runs/scenarios/monitor_v2_noprobe/*-noprobe__f{}__s*"}
H, OOS, PER = (10, 15, 20), 14851, (7, 10, 14, 20, 30, 45, 60)


def auc(up, z):
    r = rankdata(z)
    n = up.sum()
    return (r[up].sum() - n * (n + 1) / 2) / (n * (len(up) - n))


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    f = lambda x: lfilter([1 / n], [1, -(1 - 1 / n)], x)  # noqa: E731
    up, dn = f(np.maximum(d, 0)), f(np.maximum(-d, 0))
    return np.where(up + dn > 0, 100 * up / np.maximum(up + dn, 1e-300), 50.0)


def market(m):
    z = np.load("D:/Разобрать/nt/nt_hyp_data/luck/prices.npz")
    c = z[f"{m}_close"].astype(float)
    R = {n: rsi(c, n) for n in PER}
    B = json.load(open(E / "prior_s1/out/blocks.json", encoding="utf-8"))
    s = util.spec_from_file_location("oy", E / "other_years_s3/report.py")
    oy = util.module_from_spec(s)
    s.loader.exec_module(oy)
    s0 = [q for q in json.load(open(E / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    where = dict(oy.C.blocks()[0]) if m == "bin" else {k: s0 + k * OOS for k in range(261)}
    out = []
    for q in B:
        if q["market"] != m:
            continue
        a = where[q["block"]] + np.arange(OOS)
        row = dict(block=q["block"], start=int(a[0]))
        for n in PER:
            for t in (0, 1):
                v = [c[a + t + h] / c[a + t] - 1 for h in H]
                row[f"rsi{n}_{t}"] = [float(auc((x > 0)[np.abs(x) > 5e-4], -R[n][a][np.abs(x) > 5e-4])) for x in v]
        # what a call earns: the mean later move of 15 minutes, in bps, against the RSI in its outer 10, 5 and 1 percent of the block
        x = c[a + 16] / c[a + 1] - 1
        for n in (14, 30):
            z30 = -R[n][a]
            row[f"earn{n}"] = [float(1e4 * (x[z30 >= np.quantile(z30, 1 - p)].mean() - x[z30 <= np.quantile(z30, p)].mean()) / 2) for p in (.10, .05, .01)]
        if m == "bin":
            N = []
            for d in sorted(glob.glob(CELLS[q["block"][0]].format(q["block"][1:]))):
                with np.load(Path(d) / "predictions_oos.npz") as p:
                    assert int(p["extra__anchor_bar"][0]) == a[0]
                    N.append([[float(auc((x > 0)[np.abs(x) > 5e-4], p[f"direction_prob__h{j}"].astype(float)[np.abs(x) > 5e-4])) for j, x in enumerate([c[a + t + h] / c[a + t] - 1 for h in H])] for t in (0, 1)])
            row["net"] = np.mean(N, 0).tolist()
        out.append(row)
    return m, out


def ci(x):
    n, s = len(x), x.std(ddof=1) / len(x) ** .5
    k = student.ppf(.975, n - 1)
    return f"{x.mean():+.4f} [{x.mean() - k * s:+.4f}, {x.mean() + k * s:+.4f}] up {(x > 0).sum()} of {n}"


def runs(x, k, seed=1):
    r, n = np.random.default_rng(seed), len(x)
    i = (r.integers(0, n, (20000, -(-n // k)))[:, :, None] + np.arange(k)) % n
    return "[{:+.4f}, {:+.4f}]".format(*np.quantile(x[i.reshape(20000, -1)[:, :n]].mean(1), [.025, .975]))


L = []


def say(*x):
    L.append(" ".join(str(q) for q in x))
    print(L[-1])


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        D = dict(ex.map(market, ("bin", "bit")))
    CAND = [f"rsi {p}" for p in PER] + ["committee"] + [f"{x}, {n} days, to {pull}, {g:g}" for x in ("W", "M", "L1440") for n in (30, 365) for pull in ("zero", "rsi") for g in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)]
    src = {(q["market"], q["block"]): q["auc"] for q in json.load(open(E / "prior_s1/out/blocks.json", encoding="utf-8"))}
    gap = max(abs(np.mean(q[f"rsi{p}_{t}"]) - src[m, q["block"]][t][i]) for m in D for q in D[m] for i, p in enumerate(PER) for t in (0, 1))
    say(f"seven RSI on {len(src)} blocks and both moves against run.py: largest difference {gap:.1e}")
    get = lambda Q, k, t=0: np.array([np.mean(q[f"{k}_{t}"]) for q in Q])  # noqa: E731
    bi, bit = sorted(D["bin"], key=lambda q: q["start"]), D["bit"]
    net, st = np.array([np.mean(q["net"][0]) for q in bi]), {(q["market"], q["block"]): np.mean(q["R8"][0]) for q in json.load(open(E / "memory_s1/out/blocks.json", encoding="utf-8"))}
    start = np.array([st["bin", q["block"]] for q in bi])
    for n in (14, 30):
        d = get(bi, f"rsi{n}") - net
        say(f"RSI {n} - network, 23 Binance: {ci(d)}; runs of 2 {runs(d, 2)}, of 3 {runs(d, 3)}")
        for s in "ABG":
            i = [j for j, q in enumerate(bi) if q["block"][0] == s]
            say(f"   set {s}: RSI {n} - network {ci(d[i])};  RSI {n} - start {ci((get(bi, f'rsi{n}') - start)[i])};  network - start {ci((net - start)[i])}")
    for w, Q in (("2018-2020", bit[:101]), ("since 2021", bit[101:]), ("23 Binance", bi)):
        say(w, "  AUC of the reversed RSI by horizon 10 / 15 / 20 (today's move): " + "; ".join(f"{n}: " + " / ".join(f"{x:.4f}" for x in np.mean([q[f'rsi{n}_0'] for q in Q], 0)) for n in (14, 30, 60)))
    say("network by horizon: " + " / ".join(f"{x:.4f}" for x in np.mean([q["net"][0] for q in bi], 0)))
    for y in range(2018, 2026):
        i = [k for k in range(261) if str(np.datetime64("2016-12-31T19:00") + np.timedelta64(int(bit[k]["start"]), "m"))[:4] == str(y)]
        x = get(bit, "rsi30")[i] - get(bit, "rsi14")[i]
        say(y, len(i), f"RSI 30 - RSI 14 {x.mean():+.4f}, up {(x > 0).sum()}; RSI 14 {get(bit, 'rsi14')[i].mean():.4f}, RSI 30 {get(bit, 'rsi30')[i].mean():.4f}")
    for w, Q in (("since 2021", bit[101:]), ("23 Binance", bi)):
        for n in (14, 30):
            x = np.array([q[f"earn{n}"] for q in Q])
            say(f"{w}: 15 minutes in the called direction, outer 10 / 5 / 1% of the block, RSI {n}: " + " / ".join(ci(x[:, j]).split(" up")[0].replace("+0.0", "+0.0") for j in range(3)) + " bps before costs")
    old = np.array([q["auc"][1] for q in json.load(open(E / "prior_s1/out/blocks.json", encoding="utf-8")) if q["market"] == "bit"])[:101]
    now = np.array([q["auc"][0] for q in json.load(open(E / "prior_s1/out/blocks.json", encoding="utf-8")) if q["market"] == "bit"])[:101]
    say(f"the best five on 2018-2020 by the later move: {[CAND[i] for i in np.argsort(-old.mean(0))[:5]]}; by today's move: {[CAND[i] for i in np.argsort(-now.mean(0))[:5]]}")
    for n in PER:
        say(f"RSI {n} - network, 23 Binance: {ci(get(bi, f'rsi{n}') - net)}")
    d = get(bi, "rsi30") - net
    q = d.mean() / (student.ppf(.975, 22) * d.std(ddof=1) / 23 ** .5)
    say(f"RSI 30 - network: spread between blocks {d.std(ddof=1):.4f}; the lower bound stays above zero up to a common correlation of {(q * q - 1) / (q * q + 22):.2f} between the blocks (D-090)")
    (E / "prior_s1/out/check.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
