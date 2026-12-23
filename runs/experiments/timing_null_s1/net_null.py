"""timing_null_s1, N5 of the second addendum in SPEC.md: the whole procedure of ``prodf`` (policynet_s1: textbook periods, four learned products, 7 years x 3 penalties x 8 seeds,
trained on its own profit) on the trendless markets of search_null.py.
python net_null.py check: on the real market it must give the stored positions. python net_null.py <processes> <markets> <latest hour:minute> [first market] -> out/net_null.jsonl; python net_null.py report final -> out/net_null.json"""
import ctypes
import datetime
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "slow_money_s1"), str(HERE.parent / "policynet_s1")]
import data  # noqa: E402
import net_batch  # noqa: E402
import policy  # noqa: E402
from engine import bars, pnl, stats  # noqa: E402
from followup import band  # noqa: E402  (policynet_s1: a trade only when the target has moved by 0.15)
from search_null import YEARS, market  # noqa: E402

L2, SEEDS, WARM, D = (0.05, 0.2, 0.8), range(8, 16), 200 * 24, 96
GROUPS = {0: "net_null", 200: "net_null_b", 300: "net_null_c", 320: "net_null_d"}      # first market of a group -> its file (SPEC.md, second addendum)


def run(seed):
    """Every year's 24 networks on market ``seed`` (None: the real one); the yearly penalty by the unseen blocks, the mean of the eight seeds, the hourly position."""
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    t0, X = time.time(), market(bars("bitstamp"), seed)
    data.bars = lambda name: X
    H, B = data.hourly("bitstamp")
    G = policy.grid()
    channels, level = policy.bank(H, G)
    x = policy.Policy(products=4, learn_periods=False).raw(policy.Cols(channels, G), level).astype(np.float32)
    del channels
    P, every, used = np.zeros(len(H["r"])), {}, {}
    for y in YEARS:
        n, m = int((H["year"] < y).sum()) - 2, int((H["year"] <= y).sum())
        (mu, sd), state, best, full, pairs = net_batch.fit(x[WARM:n], H["r"][WARM:n], y, L2, SEEDS)
        z = np.minimum(net_batch.positions(np.ascontiguousarray(np.clip((x[n:m] - mu) / sd, -policy.CLIP, policy.CLIP), np.float32), state) / full, 1.0)
        every.update({(y, l2, s): z[:, k] for k, (l2, s) in enumerate(pairs)})
        score = best.reshape(len(L2), len(SEEDS)).mean(1)
        used[y] = L2[int(np.argmax(score))]
        P[n:m] = np.mean([every[y, used[y], s] for s in SEEDS], axis=0)
    q, W = data.to_bars(H, B, band(P)), B["year"] >= YEARS[0]
    r, w = B["r"][W], q[W]
    out = dict(seed=seed, moments=float((np.mean(w * r) - w.mean() * r.mean()) * D * 365.25), sharpe=stats(pnl(q, B["r"])[W])["sharpe"], hold=stats(r)["sharpe"], exposure=float(w.mean()),
               penalty=[used[y] for y in YEARS], sec=round(time.time() - t0))
    return out, every


def one(seed):
    return run(seed)[0]


if __name__ == "__main__":
    if sys.argv[1] == "check":
        res, every = run(None)
        Z = np.load(data.CACHE / "pos_prodf_f.npz")
        d = {y: np.array([np.abs(every[y, l2, s] - Z[f"prodf|{y}|{l2}|{s}"]).mean() for l2 in L2 for s in SEEDS]) for y in YEARS}
        print("mean difference to the stored positions of 24 networks, by year (median, largest):", {k: f"{np.median(v):.4f} {v.max():.4f}" for k, v in d.items()}, res)
        json.dump(res, open(HERE / "out/net_null_real.json", "w"))
    elif sys.argv[1] == "report" and "final" not in sys.argv:                                              # no score is shown while one of the groups may still run
        print({g: sum(1 for _ in open(HERE / f"out/{g}.jsonl")) for g in GROUPS.values() if (HERE / f"out/{g}.jsonl").exists()}, "markets; python net_null.py report final when all groups are done")
    elif sys.argv[1] == "report":
        real, L = json.load(open(HERE / "out/net_null_real.json")), [json.loads(a) for g in GROUPS.values() if (HERE / f"out/{g}.jsonl").exists() for a in open(HERE / f"out/{g}.jsonl")]
        L = list({a["seed"]: a for a in sorted(L, key=lambda a: a["seed"])}.values())
        out = dict(markets=len(L), real=real, rows={})
        for name, f in (("moments", lambda a: a["moments"]), ("sharpe", lambda a: a["sharpe"]), ("sharpe minus hold", lambda a: a["sharpe"] - a["hold"])):
            b = np.array([f(a) for a in L])
            out["rows"][name] = dict(real=f(real), p=float((1 + np.sum(b >= f(real))) / (1 + len(b))), without_a_trend=[float(v) for v in np.percentile(b, [5, 50, 95])], mean=float(b.mean()), sd=float(b.std(ddof=1)))
            o = out["rows"][name]
            print(f"prodf, {name:18s} real {o['real']:+.3f}, without a trend {o['without_a_trend'][1]:+.3f} [{o['without_a_trend'][0]:+.3f}, {o['without_a_trend'][2]:+.3f}], p {o['p']:.4f}")
        p5 = out["rows"]["moments"]["p"]
        out["N5"] = dict(p=p5, passed=p5 < .025)
        print(f"N5 prodf trained again on {len(L)} markets without a trend, return from the moments: p {p5:.4f} {'PASSES' if p5 < .025 else 'fails'}")
        json.dump(out, open(HERE / "out/net_null.json", "w"), indent=1)
    else:
        procs, N, first = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[4]) if len(sys.argv) > 4 else 0
        stop = datetime.datetime.combine(datetime.date.today(), datetime.time(*(int(v) for v in sys.argv[3].split(":"))))
        f = HERE / f"out/{GROUPS[first]}.jsonl"
        have = {json.loads(a)["seed"] for a in open(f)} if f.exists() else set()
        todo, t0 = iter([s for s in range(first, 320 if first == 300 else N) if s not in have]), time.time()
        with ProcessPoolExecutor(procs) as ex, open(f, "a") as h:
            live = {ex.submit(one, s) for _, s in zip(range(procs), todo)}
            while live:
                for q in as_completed(live):
                    live.remove(q)
                    h.write(json.dumps(q.result()) + "\n")
                    h.flush()
                    s = next(todo, None) if datetime.datetime.now() < stop else None                 # markets start in the order of their number until the clock says stop
                    if s is not None:
                        live.add(ex.submit(one, s))
                    break
        print(f"{sum(1 for _ in open(f))} markets, {time.time() - t0:.0f} s")
