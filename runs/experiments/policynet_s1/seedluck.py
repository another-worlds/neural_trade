"""policynet_s1: how much of the follow-up's differences is the luck of the seeds, and what is left with years as the unit? Written after the
independent check asked for it, with its method. One draw resamples the eight networks of every year (the same seed numbers in every arm, whose
networks share their bootstrap blocks), picks the penalty again on the drawn networks' unseen blocks, rebuilds the position, and then resamples
20-day blocks of days for both arms of a comparison. python seedluck.py [draws] [processes] -> out/seedluck.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import t as student

import data
from followup import ARMS, B, H, W, YEARS, _rep, sh

BAND, BLOCK = _rep.BAND, _rep.BLOCK
PAIRS = {"F1": ("prod", "learned", 10), "F2": ("prod", "learned", 0), "F3": ("prodf", "frozen", 10), "F4": ("prod", "manual search, best 5", 10),
         "learned - frozen": ("learned", "frozen", 10), "learned - frozen, before costs": ("learned", "frozen", 0), "prod - tanh": ("prod", "tanh", 10),
         "prodf - manual": ("prodf", "manual search, best 5", 10)}
h0 = int(np.flatnonzero(H["year"] >= 2019)[0]) - 48                                     # two days of zero position before the first test hour
last = np.searchsorted(H["h"], (B["b"] + 1) // 4 - 1, side="right") - 1                  # data.to_bars
bar = np.flatnonzero(W)
R, L, DAY = B["r"][bar], last[np.concatenate([[bar[0] - 1], bar])] - h0, _rep.day
Y = B["year"][bar][::96][: DAY[-1] + 1]


def load():
    out = {}
    for a in ARMS:
        fits, P = json.load(open(data.HERE / f"out/fits_{a}_f.json")), np.load(data.CACHE / f"pos_{a}_f.npz")
        out[a] = {}
        for y in YEARS:
            F = {(f["l2"], f["seed"]): f for f in fits if f["year"] == y}
            grid = sorted({k[0] for k in F})
            out[a][y] = dict(grid=grid, start=next(iter(F.values()))["start"], oob=np.array([[F[g, s]["oob_sharpe"] for s in range(8, 16)] for g in grid]),
                             pos=np.stack([[P[f"{a}|{y}|{g}|{s}"] for s in range(8, 16)] for g in grid]))
    return out


def band(p):
    out, cur = [], 0.0
    for x in p.tolist():
        if abs(x - cur) > BAND:
            cur = x
        out.append(cur)
    return np.array(out)


def daily(D, pick):
    """Daily returns of every arm at both costs for the networks ``pick`` (year -> eight indices)."""
    out = {}
    for a in ARMS:
        p = np.zeros(len(H["r"]) - h0)
        for y in YEARS:
            d, i = D[a][y], pick[y]
            q = d["pos"][int(np.argmax(d["oob"][:, i].mean(1)))][i].mean(0)
            p[d["start"] - h0:d["start"] - h0 + len(q)] = q
        x = band(p)[L]
        turn, x = np.abs(np.diff(x)), x[1:]                                                 # the first bar only shows the position before the test
        for c in (0, 10):
            out[a, c] = np.bincount(DAY, x * R - c * 1e-4 * turn)
    return out


def manual():
    p = np.load(data.HERE.parent / "slow_money_s1/out_rules_pos.npz")["manual search, best 5"].astype(float)
    x = p * B["r"] - 10e-4 * np.abs(np.diff(p, prepend=0.0))
    return np.bincount(DAY, x[bar])


def work(job):
    seed, n = job
    r, D, M = np.random.default_rng([seed, 5]), load(), manual()
    nb, out = len(M) // BLOCK, {k: [] for k in PAIRS}
    for _ in range(n):
        X = daily(D, {y: r.integers(0, 8, 8) for y in YEARS})
        X["manual search, best 5", 10] = M
        i = (r.integers(0, nb, nb)[:, None] * BLOCK + np.arange(BLOCK)).ravel()
        for k, (a, b, c) in PAIRS.items():
            out[k].append((sh(X[a, c]) - sh(X[b, c]), sh(X[a, c][i]) - sh(X[b, c][i])))
    return out


if __name__ == "__main__":
    draws, procs = int(sys.argv[1]) if len(sys.argv) > 1 else 1500, int(sys.argv[2]) if len(sys.argv) > 2 else 4
    X = daily(load(), {y: np.arange(8) for y in YEARS})
    X["manual search, best 5", 10] = manual()
    stored = json.load(open(data.HERE / "out/followup.json"))["tests"]
    off = max(abs(sh(X[a, c]) - sh(X[b, c]) - stored[k]["diff"]) for k, (a, b, c) in PAIRS.items() if k in ("F1", "F2", "F3", "F4"))
    assert off < 1e-6, off
    with ProcessPoolExecutor(procs) as ex:
        parts = list(ex.map(work, [(s, -(-draws // procs)) for s in range(procs)]))
    out = dict(draws=sum(len(p["F1"]) for p in parts), reproduced_to=off, tests={})
    for k, (a, b, c) in PAIRS.items():
        z = np.concatenate([np.array(p[k]) for p in parts])
        by = np.array([sh(X[a, c][Y == y]) - sh(X[b, c][Y == y]) for y in YEARS])
        w = student.ppf(0.975, 6) * by.std(ddof=1) / 7 ** 0.5
        out["tests"][k] = dict(a=a, b=b, cost=c, diff=float(sh(X[a, c]) - sh(X[b, c])), seed_sd=float(z[:, 0].std()), seeds_and_days=[float(q) for q in np.percentile(z[:, 1], (2.5, 97.5))],
                               years=dict(mean=float(by.mean()), lo=float(by.mean() - w), hi=float(by.mean() + w), by_year=[round(float(q), 2) for q in by]))
        t = out["tests"][k]
        print(f"{k:32s} {t['diff']:+.2f}  seed sd {t['seed_sd']:.2f}  seeds and days [{t['seeds_and_days'][0]:+.2f}, {t['seeds_and_days'][1]:+.2f}]  years {by.mean():+.2f} [{by.mean() - w:+.2f}, {by.mean() + w:+.2f}] {t['years']['by_year']}")
    json.dump(out, open(data.HERE / "out/seedluck.json", "w"), indent=1)
