"""deep_history_s1: three looks beside the tests, all exploratory. python extra_report.py [processes] -> prints, out/extra.json
1. Binance, 14 blocks: the size networks pretrained on Bitstamp, without tuning, against the project's network (as served and with one scale
   per horizon) and HAR.
2. The same blocks, direction: is it the years of history or the inputs? The pretrained models against the same 19 indicators fitted on
   the block's own 30 days (``freshness_s1``, arms layout and refit), and the mean of both standardised logits.
3. What the most confident bars of the better trained direction networks (new stop) earn before costs, one trade at a time; the
   threshold is the quantile of |logit| on the 60 validation days before the year."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "freshness_s1")]
from score import H, Truth  # noqa: E402
from walk_report import YEARS, tails  # noqa: E402

STOP = Path("D:/Разобрать/nt/nt_hyp_data/deep/runs/stop")


def confident(y):
    T, out = Truth("bitstamp"), []
    for arm, keys in (("lin", ["lin"]), ("sym", ["sym_s0", "sym_s1"])):
        P = {}
        for name in (str(y), f"val{y}"):
            q = [np.load(STOP / f"{y}_dirS_{k}__{name}.npz") for k in keys]
            P[name] = q[0]["minute"], np.mean([x["z"] for x in q], 0)
        mi, z = P[str(y)]
        Y, zv = np.asarray(T.fut[mi - T.minute[0]]), P[f"val{y}"][1]
        for i, h in enumerate(H):
            for q in (.95, .99, .998):
                t = np.array(tails(z[:, i], Y[:, i], np.quantile(np.abs(zv[:, i]), q), h))
                out.append(dict(arm=arm, year=y, h=int(h), q=q, n=len(t), sum=float(t.sum()), sq=float((t * t).sum())))
    return out


def fresh(args):
    """AUC on one Binance block: the pretrained network, the fresh 19 indicators, and the mean of their standardised logits."""
    import run as FR
    tag, s, n = args
    M = FR.load("binance")
    rows = lambda a, b, k=1: (lambda i: i[M["ok"][i] > 0])(np.arange(a, b, k))  # noqa: E731
    te, m0 = rows(s, s + n), int(M["minute"][0])
    y, r = np.asarray(M["fut"][te], float)[:, :3], {}
    Z = {}
    for arm in ("layout", "refit"):
        a, b, k = FR.ARMS[arm]
        i = rows(s - a, s - b, k)
        X, f = np.asarray(M["ind"][i], float), np.asarray(M["fut"][i], float)[:, :3]
        mu, sd = X.mean(0), X.std(0) + 1e-9
        A, T = np.clip((X - mu) / sd, -4, 4), np.clip((np.asarray(M["ind"][te], float) - mu) / sd, -4, 4)
        z = []
        for j in range(3):
            q = np.abs(f[:, j]) > FR.DB
            w = FR.logit(A[q], (f[q, j] > 0).astype(float))
            z.append(T @ w[:-1] / (A @ w[:-1]).std())
        Z[arm] = np.column_stack(z)
    for k in ("pre_dirS_net_s0", "pre_dirS_lin"):
        with np.load(STOP / f"{k}__{tag}.npz") as q, np.load(STOP / f"{k}__cal{tag}.npz") as c:
            p = dict(zip((q["minute"] - m0).tolist(), q["z"][:, :3]))
            Z[k] = np.array([p[i] for i in te.tolist()], float) / c["z"][:, :3].std(0)
    Z["both"] = Z["pre_dirS_net_s0"] + Z["refit"]
    Z["both, old layout"] = Z["pre_dirS_net_s0"] + Z["layout"]
    for k, z in Z.items():
        r[k] = float(np.mean([FR.auc(y[:, j], z[:, j]) for j in range(3)]))
    return tag, r


if __name__ == "__main__":
    import transfer_report as TR
    out = dict(size={}, direction={}, tests={}, confident=[])
    # 1. size
    S = {}
    for t in "AB":
        for f, b in TR.F[t].items():
            tag, old = f"{t}{f}", TR.OLD[t][f]["res"]["var"]
            S[tag] = {"network as served": old["net"][1], "network, one scale": float(np.mean([s["fit"] for s in TR.SCALED[tag].values()], 0)[1]), "HAR": old["har_cal"][1],
                      "pretrained linear": TR.size(["pre_var_lin"], tag, b)["crpss"][1], "pretrained mixer": TR.size([f"pre_var_net_s{s}" for s in range(3)], tag, b)["crpss"][1]}
    out["size"] = S
    A = {k: np.array([v[k] for v in S.values()]) for k in S["A-10"]}
    print("size, CRPSS at 15 minutes, 14 Binance blocks: " + "  ".join(f"{k} {v.mean():.4f}" for k, v in A.items()))
    # 2. direction
    J = [(f"{t}{f}", b["oos"][0], b["oos"][1]) for t in "AB" for f, b in TR.F[t].items()]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as ex:
        out["direction"] = D = dict(ex.map(fresh, J))
        for r in ex.map(confident, YEARS):
            out["confident"] += r
    for tag in D:
        D[tag]["default network"] = float(np.mean(TR.OLD[tag[0]][tag[1:]]["res"]["dir"]["net"]))
    G = {k: np.array([v[k] for v in D.values()]) for k in D["A-10"]}
    print("direction, AUC, 14 Binance blocks: " + "  ".join(f"{k} {v.mean():.4f}" for k, v in G.items()))
    for X, a, b, e in ((A, "pretrained mixer", "network, one scale", .01), (A, "pretrained mixer", "HAR", 0.), (A, "pretrained mixer", "pretrained linear", 0.), (A, "pretrained linear", "HAR", 0.),
                       (G, "layout", "default network", 0.), (G, "pre_dirS_lin", "layout", 0.), (G, "pre_dirS_net_s0", "layout", 0.), (G, "pre_dirS_net_s0", "refit", 0.),
                       (G, "both", "refit", 0.), (G, "both", "pre_dirS_net_s0", 0.), (G, "both", "default network", 0.), (G, "both, old layout", "layout", 0.)):
        r = out["tests"][f"{a} - {b}"] = TR.paired(X[a] - X[b], e)
        print(f"  {a} - {b}: {r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}], up in {r['up']} of {r['n']}")
    # 3. confident bars
    print("\ngross bps per trade of the most confident bars (threshold from the validation days); one trade at a time")
    for a in ("lin", "sym"):
        for h in H:
            for q in (.95, .99, .998):
                s = ""
                for lab, w in (("2020-22", lambda y: y < 2023), ("2023-25", lambda y: y >= 2023)):
                    k = [r for r in out["confident"] if (r["arm"], r["h"], r["q"]) == (a, h, q) and w(r["year"])]
                    n = sum(r["n"] for r in k)
                    m = sum(r["sum"] for r in k) / max(n, 1)
                    s += f"   {lab} {m:+6.1f} ± {np.sqrt(max(sum(r['sq'] for r in k) / max(n, 1) - m * m, 0) / max(n, 1)):4.1f} ({n})"
                print(f"  {a} {h:4d} min, top {1 - q:.1%}{s}")
    json.dump(out, open(HERE / "out/extra.json", "w"), indent=1)
