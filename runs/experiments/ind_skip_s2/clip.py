"""ind_skip_s2, after later.py: why does the stored comparison on other days (freshness_s1, +0.0030) show more than the network's own formula (+0.0014)? The two differ in three things: freshness_s1 cuts every standardised
input at 4 standard deviations, has a stronger penalty (1e-3 against 1e-4) and learns from every second minute. python clip.py -> out/clip.{json,txt}; descriptive: the question came from the same blocks."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from later import DB, EXP, H, HERE, LAY, OOS, TRAIN, module, setup

WAYS = {"as the network": (None, 1e-4, 1), "cut at 4": (4.0, 1e-4, 1), "stronger penalty": (None, 1e-3, 1), "every second minute": (None, 1e-4, 2), "all three": (4.0, 1e-3, 2), "cut at 3": (3.0, 1e-4, 1), "cut at 6": (6.0, 1e-4, 1)}


def one(a):
    r, p = setup()
    m, key, s = a
    q = {k: p[f"{m}_{k}"][s - LAY - 200: s + OOS + 60] for k in ("open", "high", "low", "close", "volume")}
    c, tr, te, out = q["close"], np.arange(200, 200 + TRAIN), np.arange(200 + LAY, 200 + LAY + OOS), dict(market=m, block=key)
    ahead = lambda i, h, w=0: c[i + w + h] - c[i + w]  # noqa: E731
    for name, x in dict(returns=r.S1.trailing(c), indicators=r.S1.indicators(q["open"], q["high"], q["low"], c, q["volume"])).items():
        mu, sd = x[tr].mean(0), np.maximum(x[tr].std(0), 1e-3)
        A, T = (x[tr] - mu) / sd, (x[te] - mu) / sd
        out[f"{name}: share of scored minutes with an input beyond 4"] = float((np.abs(T) > 4).any(1).mean())
        for way, (cut, l2, step) in WAYS.items():
            A1, T1 = (np.clip(A, -cut, cut), np.clip(T, -cut, cut)) if cut else (A, T)
            both = [[], []]
            for h in H:
                v = ahead(tr, h) / c[tr]
                g = np.abs(v) > DB
                g &= np.arange(TRAIN) % step == 0
                w = r.S1.newton(A1[g], (v[g] > 0).astype(float), l2)
                z = T1 @ w[:-1]
                for t in (0, 1):
                    both[t].append(r.auc(ahead(te, h, t) / c[te + t], z))
            out[f"{name}, {way}"] = [float(np.mean(q)) for q in both]
    return out


def main():
    r = module(EXP / "other_years_s3/report.py", "other_years_report")
    s0 = [q for q in json.load(open(EXP / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    J = [("bin", k, s) for k, s in r.C.blocks()[0]] + [("bit", k, s0 + k * OOS) for k in range(261)]
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(one, J, chunksize=4))
    json.dump(R, open(HERE / "out/clip.json", "w", encoding="utf-8"), indent=0)
    boot = module(EXP / "fold_corr_s1/run.py", "fold_corr_run").boot
    S = {"261 Bitstamp blocks": [q for q in R if q["market"] == "bit"], "since 2021": [q for q in R if q["market"] == "bit"][101:], "23 Binance blocks": [q for q in R if q["market"] == "bin"]}
    L = []
    for where, Q in S.items():
        L.append(f"{where}: share of minutes with an input beyond 4 standard deviations: returns {100 * np.mean([q['returns: share of scored minutes with an input beyond 4'] for q in Q]):.1f} %, indicators {100 * np.mean([q['indicators: share of scored minutes with an input beyond 4'] for q in Q]):.1f} %")
        for t, move in ((0, "today's move"), (1, "the later move")):
            v = lambda k: np.array([q[k][t] for q in Q])  # noqa: E731, B023
            f = (lambda x: r.ci(x)) if "Binance" in where else (lambda x: boot(x))
            for name in ("returns", "indicators"):
                for way in WAYS:
                    b, x = f(v(f"{name}, {way}") - v(f"{name}, as the network")), v(f"{name}, {way}")
                    L.append(f"   {move:15} {name:10} {way:20} AUC {x.mean():.4f}, against the network's way {b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]")
            for way in ("as the network", "cut at 4", "all three"):
                b = f(v(f"indicators, {way}") - v(f"returns, {way}"))
                L.append(f"   {move:15} indicators - returns, {way:20} {b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}]")
    (HERE / "out/clip.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
