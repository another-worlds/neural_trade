"""Scores of deep_history_s1 predictions. python score.py <run dir> [test names] -> a table by job, and <run dir>/scores.json"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm, rankdata

DATA = Path("D:/Разобрать/nt/nt_hyp_data/deep")
H = np.array([10, 15, 20, 60, 240])


def auc(y, s):
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def crps(x, sd):
    """CRPS of a zero-mean Gaussian with standard deviation ``sd``."""
    u = x / sd
    return sd * (u * (2 * norm.cdf(u) - 1) + 2 * norm.pdf(u) - 1 / np.sqrt(np.pi))


class Truth:
    cache = {}

    def __new__(cls, name):
        if name not in cls.cache:
            o = object.__new__(cls)
            d = DATA / name
            o.fut, o.futrv, o.minute = np.load(d / "fut.npy", mmap_mode="r"), np.load(d / "futrv.npy", mmap_mode="r"), np.load(d / "minute.npy")
            cls.cache[name] = o
        return cls.cache[name]


def score(tower, market, minute, z, sd0=None):
    T = Truth(market)
    i = minute - T.minute[0]
    y = np.asarray(T.fut[i])
    if tower == "dir":
        a = [auc(y[m, k] > 0, z[m, k]) for k in range(len(H)) for m in [y[:, k] != 0]]
        e = [float(np.mean(np.logaddexp(0, np.where(y[m, k] > 0, -z[m, k], z[m, k])))) for k in range(len(H)) for m in [y[:, k] != 0]]
        return dict(auc=float(np.mean(a[:3])), auc60=a[3], auc240=a[4], bce=float(np.mean(e[:3])), n=len(minute))
    sd = np.sqrt(np.exp(z) * 1e-6 * H)
    c = [crps(y[:, k], sd[:, k]) for k in range(len(H))]
    c0 = [crps(y[:, k], np.full(len(y), y[:, k].std() if sd0 is None else sd0[k])) for k in range(len(H))]
    t = np.asarray(T.futrv[i]) * (1e6 / H) + 1e-3
    q = [float(np.mean(z[:, k] + t[:, k] * np.exp(-z[:, k]))) for k in range(len(H))]
    return dict(crpss15=float(1 - c[1].mean() / c0[1].mean()), crpss60=float(1 - c[3].mean() / c0[3].mean()), qlike=float(np.mean(q[:3])), n=len(minute))


if __name__ == "__main__":
    d = Path(sys.argv[1])
    want = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    plan = {j["key"]: j for j in json.load(open(Path(__file__).parent / "plans" / f"{d.name}.json", encoding="utf-8"))["jobs"]}
    out = {}
    for ln in open(d / "done.jsonl", encoding="utf-8"):
        r = json.loads(ln)
        for name, (mk, *_rest) in plan[r["key"]]["tests"].items():
            if want and name not in want:
                continue
            with np.load(d / f"{r['key']}__{name}.npz") as q:
                s = score(r["tower"], mk, q["minute"], q["z"])
            out[f"{r['key']}|{name}"] = s
            print(f"{r['key']:22s} {name:10s} {'  '.join(f'{k} {v:.4f}' for k, v in s.items() if k != 'n')}   val {r['best_val']:.5f} at {r['best_step']}/{r['steps']}, {r['seconds']:.0f} s, {r['params']} weights", flush=True)
    json.dump(out, open(d / "scores.json", "w"))
