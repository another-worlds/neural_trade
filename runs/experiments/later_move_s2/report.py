"""later_move_s2: the tests of SPEC.md. python report.py -> prints, out/report.json. Written before the first network of the study was trained.
python report.py dry: the code on the stored networks of unseen_days_s2 in the place of both arms (every difference must be zero); writes nothing."""
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(EXP / "deep_history_s1"), str(EXP / "seriesnet_s1")]


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


D = module(EXP / "delay_s1/run.py", "delay_run")                      # rows, moves, AUC, the linear models, the stored default network
RUNS, SEEDS, DRY = Path("D:/Разобрать/nt/nt_hyp_data/deep/runs"), range(5), sys.argv[1:] == ["dry"]


def forecasts(arm, where, minutes, dry):
    """The logits of the five seeds at the given minutes."""
    out = []
    for x in SEEDS:
        with np.load(RUNS / (f"unseen/dir_net_s{x % 3}__{where}.npz" if dry else f"later/{arm}_s{x}__{where}.npz")) as q:
            at = {int(m): i for i, m in enumerate(q["minute"])}
            out.append(q["z"][[at[int(m)] for m in minutes], :3].astype(float))
    return out


def block(a):
    key, s, F, spread, dry = a
    M = D.load("binance")
    te = D.rows(M, s, s + D.N - 10)
    minutes = np.asarray(M["minute"][te])
    Z = {k: forecasts(k, key, minutes, dry) for k in ("later", "today")}
    lin = {k: D.predict(f, M, te) for k, f in F.items()}
    Z.update({"linear, later": [lin["+1"]], "linear, today": [lin["close"]], "network": [z[te - s] for z in D.stored(key, s)["network"]],
              "later, mean of logits": [np.mean(Z["later"], 0)], "today, mean of logits": [np.mean(Z["today"], 0)]})
    if spread:
        Z["later + linear, later"] = [np.mean(Z["later"], 0) / spread["later"] + lin["+1"] / spread["+1"]]
    y = D.moves(M, te, "close")
    return key, dict(n=len(te), arms={k: dict(auc=D.aucs(M, te, z), path=D.path(M, te, z)) for k, z in Z.items()},
                     seeds={k: [float(np.mean([D.FR.auc(y[:, j], z[:, j]) for j in range(3)])) for z in Z[k]] for k in ("later", "today")})


def quiet():
    D.quiet()


def years(start):
    return D.years(start)


def text(r):
    return f"{r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] up in {r['up']} of {r['n']}"


if __name__ == "__main__":
    from transfer_report import paired
    t0 = time.time()
    J = module(EXP / "har_plus_s1/run.py", "har_plus_run").blocks()[0]
    J = [(k, s) for k, s in J if k[0] == "G" or not DRY]
    with ProcessPoolExecutor(6, initializer=quiet) as ex:
        F = dict(ex.map(years, ("close", "+1")))
        spread = None
        if not DRY:
            B = D.load("bitstamp")
            with np.load(RUNS / "later/later_s0__val.npz") as q:
                minutes = q["minute"]
            i = minutes - int(B["minute"][0])
            spread = dict(later=np.mean(forecasts("later", "val", minutes, False), 0).std(0), **{"+1": D.predict(F["+1"], B, i).std(0)})
        R = dict(ex.map(block, [(k, s, F, spread, DRY) for k, s in J]))
    K, arms = list(R), list(next(iter(R.values()))["arms"])
    A = {a: {s: np.array([np.mean(R[k]["arms"][a]["auc"][s]) for k in K]) for s in D.STARTS} for a in arms}
    out = dict(blocks=K, level={a: {s: float(v.mean()) for s, v in q.items()} for a, q in A.items()}, tests={}, beside={}, seeds={})
    print(f"{len(K)} Binance blocks, {time.time() - t0:.0f} s. AUC by where the move starts")
    for a in arms:
        kept = {s: (A[a][s].mean() - .5) / (A[a]["close"].mean() - .5) for s in ("+1", "+5")}
        print(f"  {a:24s}", " ".join(f"{s} {v:.4f}" for s, v in out["level"][a].items()), f"| kept after 1 minute {kept['+1']:.0%}, after 5 {kept['+5']:.0%} | confident 5%, bps in 30 minutes: "
              f"{np.mean([np.sum(R[k]['arms'][a]['path']['top']) for k in K]):+.2f}")
    d = lambda a, b, on=None: (A[a]["close"] - A[b]["close"])[[on is None or k[0] in on for k in K]]  # noqa: E731
    for t, a, b, eff in (("L1", "later", "today", .003), ("L2", "later", "linear, later", .002)):
        r = out["tests"][t] = dict(paired(d(a, b), eff), a=a, b=b)
        print(f"{t} {a} - {b}: {text(r)}, break-even correlation {r['break_even_zero']} / {r['break_even_effect']} -> {'PASSES' if r['passed'] else 'fails'}")
    e = np.array([np.mean([R[k]["seeds"]["later"][x] - R[k]["seeds"]["today"][x] for k in K]) for x in SEEDS])
    out["seeds"] = dict(paired(e, 0.0), each=e.round(5).tolist(), level={a: np.mean([R[k]["seeds"][a] for k in K], 0).round(5).tolist() for a in ("later", "today")})
    print("L1 by seed:", " ".join(f"{x:+.4f}" for x in e), "| over the five seeds", text(out["seeds"]), "| AUC of the seeds:", out["seeds"]["level"])
    for lab, on in (("all", None), ("14 older", "AB"), ("9 newer", "G")):
        if DRY and on == "AB":
            continue
        for a, b in (("later", "today"), ("later", "linear, later"), ("later", "network"), ("today", "network"), ("linear, later", "network"), ("later, mean of logits", "today, mean of logits"),
                     ("later, mean of logits", "linear, later"), *([] if DRY else [("later + linear, later", "linear, later"), ("later + linear, later", "network")])):
            r = out["beside"][f"{lab}: {a} - {b}"] = paired(d(a, b, on), 0.0)
            print(f"  {lab:9s} {a} - {b}: {text(r)}")
    if not DRY:
        out["paths"] = {a: {w: np.mean([R[k]["arms"][a]["path"][w] for k in K], 0).round(4).tolist() for w in ("all", "top")} for a in arms}
        json.dump(out, open(HERE / "out/report.json", "w"), indent=1)
