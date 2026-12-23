"""unseen_days_s2: the tests of SPEC.md. python report.py [processes] -> prints, out/report.json. Written before any prediction on these days was scored."""
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "deep_history_s1"), str(HERE.parent / "freshness_s1")]
import run as FR  # noqa: E402  (freshness_s1/run.py: the 19 indicators, the logistic, the metrics)
from plan import BLOCKS, N, OUT  # noqa: E402

NET = "D:/Разобрать/nt/nt_exp_333/runs/scenarios/monitor_v2_noprobe/*-noprobe__f{f}__s*"
LAY, SEEDS = FR.LAG + FR.TRAIN, (0, 1, 2)


def tails(z, y, thr, h):
    out, last = [], -10**9
    for i in np.flatnonzero(np.abs(z) > thr):
        if i >= last + h:
            out.append(float(np.sign(z[i]) * y[i] * 1e4))
            last = i
    return out


def block(a):
    tag, s = a
    M = FR.load("binance")
    rows = lambda a, b, k=1: (lambda i: i[M["ok"][i] > 0])(np.arange(max(a, 1500), b, k))  # noqa: E731
    te, m0 = rows(s, s + N), int(M["minute"][0])
    y = np.asarray(M["fut"][te], float)[:, :3]

    def pred(key, name, at):
        with np.load(OUT / f"{key}__{name}.npz") as q:
            p = dict(zip((q["minute"] - m0).tolist(), q["z"][:, :3].astype(float)))
        return np.array([p[i] for i in at.tolist()])

    def fit(a, b, k, feats, at):
        """The logistic trained on the rows a .. b: its logits over their spread on the training rows, at every row set of ``at``."""
        i = rows(s - a, s - b, k)
        X, f = feats(i), np.asarray(M["fut"][i], float)[:, :3]
        mu, sd = X.mean(0), X.std(0) + 1e-9
        A, T = np.clip((X - mu) / sd, -4, 4), [np.clip((feats(j) - mu) / sd, -4, 4) for j in at]
        out = [[] for _ in at]
        for j in range(3):
            q = np.abs(f[:, j]) > FR.DB
            w = FR.logit(A[q], (f[q, j] > 0).astype(float))[:-1]
            for o, t in zip(out, T):
                o.append(t @ w / (A @ w).std())
        return [np.column_stack(o) for o in out], len(i)

    ca = rows(s - 30079, s - 79, 5)
    ind = lambda i: np.asarray(M["ind"][i], float)  # noqa: E731
    lc = np.log(np.asarray(M["close"], float))
    ret = lambda i: np.column_stack([lc[i] - lc[i - k] for k in (1, 5, 10, 15, 20, 30, 59)] + [0.5 * np.asarray(M["lvar"][i, 2], float)])  # noqa: E731
    Z, C = {}, {}
    (Z["refit"], C["refit"]), n_refit = fit(LAY, 80, 2, ind, (te, ca))
    if s - LAY >= 1500:
        Z["layout"], Z["skip8"] = fit(LAY, FR.LAG, 2, ind, (te,))[0][0], fit(LAY, FR.LAG, 2, ret, (te,))[0][0]
    for x in SEEDS:
        Z[f"deep s{x}"], C[f"deep s{x}"] = pred(f"dir_net_s{x}", tag, te), pred(f"dir_net_s{x}", f"cal{tag}", ca)
    Z["years, linear"] = pred("dir_lin", tag, te)
    dz, dc = (np.mean([q[f"deep s{x}"] for x in SEEDS], 0) for q in (Z, C))
    sd = dc.std(0)
    Z["deep"], Z["both"], C["both"] = dz, dz / sd + Z["refit"], dc / sd + C["refit"]
    r = dict(start=int(M["minute"][s]), n=len(te), refit_rows=n_refit, auc={}, tails={})
    keep = np.ones(len(te), bool)
    cells = sorted(glob.glob(NET.format(f=tag[1:]))) if tag[0] == "G" else []
    if cells:
        P = [(np.load(Path(d) / "predictions_oos.npz"), np.load(Path(d) / "predictions_cal.npz")) for d in cells]
        at = P[0][0]["extra__anchor_bar"]
        assert at[0] == s and len(at) == N, (tag, at[0], s)
        keep = np.isin(te, at)
        pos = te[keep] - s
        r["auc"]["net"] = [float(np.mean([FR.auc(y[keep, j], o[f"direction_prob__h{j}"][pos]) for o, _ in P])) for j in range(3)]
        r["net_seeds"] = [[FR.auc(y[keep, j], o[f"direction_prob__h{j}"][pos]) for j in range(3)] for o, _ in P]
        close, tr = np.asarray(M["close"], float), np.arange(s - LAY, s - LAY + FR.TRAIN)
        raw, scaled = [], []
        for o, c in P:
            for store, on in ((raw, False), (scaled, True)):
                v = []
                for j, h in enumerate(FR.H):
                    d = close[tr + h] - close[tr]
                    Y, last = o["y"][:, j], o["last_close"]
                    so, sc = (np.sqrt(q[f"variance_scaled__h{j}"]) * float(c["pred_scale"]) for q in (o, c))
                    k = FR.fit_k(c["y"][:, j] / c["last_close"], sc / c["last_close"]) if on else 1.0
                    v.append(1 - float(np.mean(FR.crps(Y, k * so / last * last))) / float(np.mean(FR.crps(Y - d.mean(), np.full(len(Y), d.std())))))
                store.append(v)
        r["size"] = {"net as served": np.mean(raw, 0).tolist(), "net": np.mean(scaled, 0).tolist()}
    for k, z in Z.items():
        r["auc"][k] = [FR.auc(y[keep, j], z[keep, j]) for j in range(3)]
    for q in (.95, .99):
        for j, h in enumerate(FR.H):
            r["tails"][f"{h} min, top {1 - q:.0%}"] = tails(Z["both"][:, j], y[:, j], np.quantile(np.abs(C["both"][:, j]), q), int(h))
    return tag, r


if __name__ == "__main__":
    import transfer_report as TR
    TR.RUN = OUT
    TR.done = {json.loads(ln)["key"] for ln in open(OUT / "done.jsonl", encoding="utf-8")}
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as ex:
        R = dict(ex.map(block, BLOCKS.items()))
    for k, r in R.items():
        if k[0] == "G":
            r["size"]["size"] = TR.size([f"var_net_s{x}" for x in SEEDS], k, dict(train=[BLOCKS[k] - LAY, FR.TRAIN]))["crpss"]
    steps = {json.loads(ln)["key"]: [json.loads(ln)[q] for q in ("best_step", "steps", "first_val", "best_val")] for ln in open(OUT / "done.jsonl", encoding="utf-8")}
    G = [k for k in R if k[0] == "G"]
    lev = lambda a, on: np.array([np.mean(R[k]["auc"][a]) for k in on])  # noqa: E731
    siz = lambda a: np.array([R[k]["size"][a][1] for k in G])  # noqa: E731
    out = dict(blocks=R, steps=steps, level={}, tests={}, side={}, money={})
    print("training:", steps)
    for lab, on in (("G", G), ("E", [k for k in R if k[0] == "E"]), ("all", list(R))):
        out["level"][lab] = {a: float(lev(a, on).mean()) for a in R["G-10"]["auc"] if all(a in R[k]["auc"] for k in on)}
        print(f"AUC, {len(on)} blocks {lab}: " + "  ".join(f"{a} {v:.4f}" for a, v in out["level"][lab].items()))
    out["level"]["size"] = {a: float(siz(a).mean()) for a in R["G-10"]["size"]}
    print("CRPSS at 15 minutes, 9 blocks G: " + "  ".join(f"{a} {v:.4f}" for a, v in out["level"]["size"].items()))

    def show(store, name, what, d, eff):
        r = out[store][name] = dict(TR.paired(d, eff), what=what, by_block=[round(float(x), 5) for x in d])
        print(f"{name:4s} {what:34s} {r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]  up in {r['up']} of {r['n']}  break-even correlation {r['break_even_zero']} / {r['break_even_effect']}  "
              + ("PASS" if r["passed"] else "fail") * (store == "tests"))

    show("tests", "U1", "both - net, AUC", lev("both", G) - lev("net", G), .010)
    show("tests", "U2", "refit - net, AUC", lev("refit", G) - lev("net", G), .005)
    show("tests", "U3", "both - refit, AUC, 13 blocks", lev("both", R) - lev("refit", R), 0.)
    show("tests", "U4", "size - net, CRPSS", siz("size") - siz("net"), .005)
    print("beside them")
    for a, b, on in (("deep", "net", G), ("deep s0", "net", G), ("deep s1", "net", G), ("deep s2", "net", G), ("years, linear", "net", G), ("layout", "net", G), ("skip8", "net", G), ("both", "deep", list(R)),
                     ("deep", "years, linear", list(R)), ("deep", "refit", list(R)), ("refit", "layout", G)):
        show("side", f"{a} - {b}", f"{a} - {b}, {len(on)} blocks", lev(a, on) - lev(b, on), 0.)
    show("side", "size - net as served", "size - net as served", siz("size") - siz("net as served"), 0.)
    print("\nthe most confident bars of `both`, one trade at a time, 13 blocks")
    for k in R["G-10"]["tails"]:
        t = np.concatenate([R[b]["tails"][k] for b in R])
        out["money"][k] = dict(n=len(t), gross_bps=float(t.mean()), se=float(t.std(ddof=1) / len(t) ** .5), right=float((t > 0).mean()), break_even_per_side=float(t.mean() / 2), blocks_up=int(sum(np.mean(R[b]["tails"][k]) > 0 for b in R if R[b]["tails"][k])))
        print(f"  {k}: {len(t)} trades, {t.mean():+.2f} ± {t.std(ddof=1) / len(t) ** .5:.2f} bps before costs, {np.mean(t > 0):.0%} right, pays at most {t.mean() / 2:.2f} bps per side")
    json.dump(out, open(HERE / "out/report.json", "w"), indent=1)
