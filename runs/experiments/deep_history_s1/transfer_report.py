"""Tests T1-T4 of deep_history_s1 on the 14 Binance blocks, with the project's metrics: AUC on moves beyond 5 bps; CRPSS in dollars, one
sigma scale per horizon fitted on the block's calibration days, the constant from its training days (seriesnet_s1/run_s1.py). The default
network appears twice: ``net`` as served, ``net_k`` with the same one scale per horizon (seriesnet_s1/net_scale.py). T2 is judged on ``net_k``.
python transfer_report.py -> out/transfer.json; blocks without a finished job are skipped."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "seriesnet_s1"))
from run_s1 import H, Market, auc, crps, fit_k, rng  # noqa: E402

RUN = Path("D:/Разобрать/nt/nt_hyp_data/deep/runs/transfer")
CSV = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
F = json.load(open(HERE.parent / "seriesnet_s1/folds.json", encoding="utf-8"))
OLD = {t: json.load(open(HERE.parent / f"seriesnet_s1/out/{t.lower()}1.json", encoding="utf-8")) for t in "AB"}
SCALED = json.load(open(HERE.parent / "seriesnet_s1/out/net_scale.json", encoding="utf-8"))
done = {json.loads(ln)["key"] for ln in open(RUN / "done.jsonl", encoding="utf-8")}
mk = Market(CSV)
M0 = int(np.load("D:/Разобрать/nt/nt_hyp_data/deep/binance/minute.npy", mmap_mode="r")[0])


def pred(key, name):
    """Predictions of one job on one block (rows of the market file, z), or None."""
    if key not in done:
        return None
    with np.load(RUN / f"{key}__{name}.npz") as q:
        return q["minute"] - M0, q["z"].astype(float)


def direction(keys, tag):
    v = [p for p in (pred(k, tag) for k in keys) if p is not None]
    if not v:
        return None
    a = v[0][0]
    y = mk.y(a)
    each = [[auc(y[:, i], z[:, i]) for i in range(3)] for _, z in v]
    ens = [auc(y[:, i], np.mean([z[:, i] for _, z in v], 0)) for i in range(3)]
    return dict(auc=np.mean(each, 0).tolist(), ens=ens, seeds=len(v), rows=len(a))


def size(keys, tag, f):
    v = [(p, c) for p, c in ((pred(k, tag), pred(k, f"cal{tag}")) for k in keys) if p is not None]
    if not v:
        return None
    a, ca, tr = v[0][0][0], v[0][1][0], rng(f["train"])
    y, yc, last = mk.y(a), mk.y(ca), mk.close[a]

    def crpss(zo, zc):
        out = []
        for i, h in enumerate(H):
            d = mk.close[tr + h] - mk.close[tr]
            c0 = np.mean(crps(y[:, i] * last - d.mean(), np.full(len(a), d.std())))
            so, sc = (np.sqrt(np.exp(z[:, i]) * 1e-6 * h) for z in (zo, zc))
            out.append(1.0 - float(np.mean(crps(y[:, i] * last, fit_k(yc[:, i], sc) * so * last))) / float(c0))
        return out

    return dict(crpss=np.mean([crpss(o[1], c[1]) for o, c in v], 0).tolist(), ens=crpss(np.mean([o[1] for o, _ in v], 0), np.mean([c[1] for _, c in v], 0)),
                seeds=len(v), rows=len(a))


def paired(d, eff):
    d = np.array(d, float)
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    lo, hi = m - tdist.ppf(.975, n - 1) * se, m + tdist.ppf(.975, n - 1) * se
    r = dict(n=n, mean=round(m, 4), lo=round(lo, 4), hi=round(hi, 4), up=int((d > 0).sum()), effect=eff, passed=bool(m >= eff and lo > 0))
    for k, e in (("break_even_zero", 0.0), ("break_even_effect", eff)):
        q = (m - e) / max(m - lo, 1e-12)
        r[k] = round((q * q - 1) / (q * q + n - 1), 2) if q > 1 else None
    return r


if __name__ == "__main__":
    res = {}
    for t in "AB":
        for f, b in F[t].items():
            tag, r = f"{t}{f}", {}
            for tower, fn in (("dir", lambda k: direction(k, tag)), ("var", lambda k: size(k, tag, b))):
                r[tower] = {n: fn(k) for n, k in (("lin", [f"pre_{tower}_lin"]), ("untuned", [f"pre_{tower}_net_s{s}" for s in range(3)]),
                                                 ("tuned", [f"tuned_{tower}_{tag}_s{s}" for s in range(3)]), ("scratch", [f"scratch_{tower}_{tag}_s0"]))}
            old = OLD[t][f]["res"]
            r["dir"].update({k: dict(auc=old["dir"][k]) for k in ("net", "logit", "L60") if k in old["dir"]})
            r["var"].update({k: dict(crpss=old["var"][k]) for k in ("net", "har_cal", "V120", "y") if k in old["var"]})
            r["var"]["net_k"] = dict(crpss=np.mean([s["fit"] for s in SCALED[tag].values()], 0).tolist())
            res[tag] = r

    def table(tower, key, pick):
        arms = [a for a in ("net", "net_k", "logit", "L60", "har_cal", "V120", "y", "lin", "untuned", "tuned", "scratch") if any(r[tower].get(a) for r in res.values())]
        for a in arms:
            v = [pick(r[tower][a][key]) for r in res.values() if r[tower].get(a)]
            print(f"  {tower} {a:9s} {key} {np.mean(v):.4f} over {len(v)} blocks" + (f", mean of the seeds' outputs {np.mean([pick(r[tower][a]['ens']) for r in res.values() if r[tower].get(a)]):.4f}" if "ens" in (next(iter(res.values()))[tower].get(a) or {}) else ""))

    table("dir", "auc", np.mean)
    table("var", "crpss", lambda v: v[1])
    out = dict(blocks=res, tests={})
    for name, tower, a, b, key, pick, eff in (("T1", "dir", "tuned", "net", "auc", np.mean, .010), ("T2", "var", "tuned", "net_k", "crpss", lambda v: v[1], .010),
                                              ("tuned - network as served, size", "var", "tuned", "net", "crpss", lambda v: v[1], .010),
                                              ("T3", "dir", "tuned", "scratch", "auc", np.mean, .005), ("T4", "var", "tuned", "scratch", "crpss", lambda v: v[1], .005),
                                              ("tuned - untuned, direction", "dir", "tuned", "untuned", "auc", np.mean, 0.), ("tuned - untuned, size", "var", "tuned", "untuned", "crpss", lambda v: v[1], 0.),
                                              ("untuned - net, direction", "dir", "untuned", "net", "auc", np.mean, .010), ("untuned - net_k, size", "var", "untuned", "net_k", "crpss", lambda v: v[1], .010),
                                              ("untuned - lin, direction", "dir", "untuned", "lin", "auc", np.mean, .005), ("untuned - lin, size", "var", "untuned", "lin", "crpss", lambda v: v[1], .005),
                                              ("tuned - logit, direction", "dir", "tuned", "logit", "auc", np.mean, 0.), ("tuned - HAR, size", "var", "tuned", "har_cal", "crpss", lambda v: v[1], 0.)):
        d = [pick(r[tower][a][key]) - pick(r[tower][b][key]) for r in res.values() if r[tower].get(a) and r[tower].get(b)]
        if len(d) > 2:
            out["tests"][name] = paired(d, eff)
            print(name, json.dumps(out["tests"][name]))
    (HERE / "out").mkdir(exist_ok=True)
    json.dump(out, open(HERE / "out/transfer.json", "w"), indent=1)
