"""har_plus_s1: the tests of SPEC.md. python report.py -> prints, out/report.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "deep_history_s1"), str(HERE.parent / "seriesnet_s1")]
from run import COLS, blocks, module  # noqa: E402

runs = module(HERE.parent / "shape_s1/report.py", "shape_report").runs           # the interval of shape_s1: runs of 6 neighbouring blocks resampled
EFFECT, ARMS = .002, ("served", *COLS)


def f(r):
    return f"{r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]  up in {r['up']} of {r['n']}"


def stored():
    """CRPSS at 15 minutes of the default network with one scale and of the deep size networks on the 23 Binance blocks, as the earlier reports have them."""
    seen = json.load(open(HERE.parent / "deep_history_s1/out/extra.json", encoding="utf-8"))["size"]
    new = json.load(open(HERE.parent / "unseen_days_s2/out/report.json", encoding="utf-8"))["blocks"]
    J, old = blocks()
    out = {}
    for k, _ in J:
        r = new[k]["size"] if k[0] == "G" else seen[k]
        out[k] = dict(net=r["net"][1], size=r["size"][1], har=old[k]) if k[0] == "G" else dict(net=r["network, one scale"], size=r["pretrained mixer"], har=r["HAR"])
        assert abs(out[k]["har"] - old[k]) < 1e-6, k
    return out


if __name__ == "__main__":
    from transfer_report import paired
    B, N = json.load(open(HERE / "out/bitstamp.json")), json.load(open(HERE / "out/binance.json"))
    V = {a: np.array([r["arms"][a]["crpss"] for r in B]) for a in ARMS}
    rng, year, out = np.random.default_rng(0), np.array([int(r["day"][:4]) for r in B]), dict(tests={}, bitstamp={}, binance={})
    print(f"{len(B)} Bitstamp blocks, {B[0]['day']} to {B[-1]['day']}: CRPSS at 10, 15, 20 minutes; the 99% interval holds at 15; against har at 15")
    for a in ARMS:
        r = runs(V[a][:, 1] - V["har"][:, 1], rng)
        out["bitstamp"][a] = dict(level=V[a].mean(0).tolist(), held99=float(np.mean([b["arms"][a]["held99"] for b in B])), against_har=r, other_horizons=(V[a] - V["har"]).mean(0).tolist(),
                                  years={int(y): float((V[a] - V["har"])[year == y, 1].mean()) for y in np.unique(year)})
        print(f"  {a:10s}", " ".join(f"{x:.4f}" for x in V[a].mean(0)), f" {out['bitstamp'][a]['held99']:.1%}  {f(r)}" if a != "har" else f" {out['bitstamp'][a]['held99']:.1%}")
    for t, a, b in (("H1", "all", "har"), ("H2", "all_year", "all"), ("H3", "trees_year", "all_year")):
        r = out["tests"][t] = dict(runs(V[a][:, 1] - V[b][:, 1], np.random.default_rng(1)), a=a, b=b, effect=EFFECT)
        r["passed"] = bool(r["mean"] >= EFFECT and r["lo"] > 0)
        print(f"{t} {a} - {b}: {f(r)} -> {'PASSES' if r['passed'] else 'fails'}")
    for a in ("all", "all_year", "trees_year"):
        print(f"  {a} - har by year:", " ".join(f"{y} {v:+.4f}" for y, v in out["bitstamp"][a]["years"].items()))
    K, old = list(N), stored()
    W = {a: np.array([N[k]["arms"][a]["crpss"] for k in K]) for a in ARMS}
    X = {k: np.array([old[q][k] for q in K]) for k in ("net", "size")}
    print(f"\n{len(K)} Binance blocks: CRPSS at 10, 15, 20 minutes; the 99% interval holds; against har at 15")
    for a in ARMS:
        r = paired(W[a][:, 1] - W["har"][:, 1], EFFECT) if a != "har" else None
        out["binance"][a] = dict(level=W[a].mean(0).tolist(), held99=float(np.mean([N[k]["arms"][a]["held99"] for k in K])), against_har=r, by_block=dict(zip(K, W[a][:, 1].round(5).tolist())))
        print(f"  {a:10s}", " ".join(f"{x:.4f}" for x in W[a].mean(0)), f" {out['binance'][a]['held99']:.1%}", f(r) if r else "")
    r = out["tests"]["H4"] = dict(paired(W["all"][:, 1] - W["har"][:, 1], EFFECT), a="all", b="har")
    print(f"H4 all - har: {f(r)}, break-even correlation {r['break_even_zero']} / {r['break_even_effect']} -> {'PASSES' if r['passed'] else 'fails'}")
    out["beside"] = {}
    for a in ("har", "all", "all_year", "trees_year"):
        for b in ("net", "size"):
            q = out["beside"][f"{a} - {b}"] = paired(W[a][:, 1] - X[b], 0.0)
            print(f"  {a} - {'default network, one scale' if b == 'net' else 'deep size networks'}: {f(q)}")
    out["levels_stored"] = {k: float(v.mean()) for k, v in X.items()}
    json.dump(out, open(HERE / "out/report.json", "w"), indent=1)
