"""policynet_s1, the walk-forward of README.md. python run.py <processes> [arms] [tag] -> out/fits_<arm>.json; python report.py afterwards.
The tag ``_f`` is the follow-up of README.md: seeds 8 to 15, penalties 0.05, 0.2, 0.8, files with the tag, the products' weights stored."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402

import data  # noqa: E402
import policy  # noqa: E402

ARMS = dict(learned=dict(products=0, learn_periods=True), frozen=dict(products=0, learn_periods=False), prod=dict(products=4, learn_periods=True),
            prodf=dict(products=4, learn_periods=False), tanh=dict(products=4, learn_periods=True, kind="tanh"))
YEARS, L2, SEEDS, WARM = range(2019, 2026), (0.01, 0.05, 0.2), range(8), 200 * 24
_H = {}


def one(task):
    arm, y, l2, seed = task
    if "H" not in _H:
        _H["H"], _ = data.hourly("bitstamp")
        _H["A"], _H["lv"] = data.load("bitstamp")
    H, A, lv = _H["H"], _H["A"], _H["lv"]
    n, m = int((H["year"] < y).sum()) - 2, int((H["year"] <= y).sum())      # the last two training hours would earn in the test year
    P = policy.grid()
    if _H.get("y") != y:
        _H.update(y=y, R=policy.Cols({c: a[WARM:n] for c, a in A.items()}, P), T=policy.Cols({c: a[n:m] for c, a in A.items()}, P))
    net = policy.Policy(seed=1000 * y + seed, **ARMS[arm])
    info = policy.fit(net, _H["R"], lv[WARM:n], H["r"][WARM:n].astype(np.float32), seed=1000 * y + seed, l2=l2)
    p = np.minimum(net.position(_H["T"], lv[n:m]) / net.full, 1.0)
    w = {k: v.round(3).tolist() for k, v in net.p.items() if k in (("w", "b", "c") if seed < 8 else ("w", "b", "c", "A", "B"))}
    return dict(arm=arm, year=y, l2=l2, seed=seed, start=n, full=net.full, weights=w, **info), p.astype(np.float32)


if __name__ == "__main__":
    t0 = time.time()
    if os.name == "nt":      # below normal priority, inherited by the workers: other jobs on this machine go first
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    arms = sys.argv[2].split(",") if len(sys.argv) > 2 else ["learned", "frozen", "prod"]
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    if tag:
        L2, SEEDS = (0.05, 0.2, 0.8), range(8, 16)
    tasks = [(a, y, l2, s) for y in YEARS for a in arms for l2 in L2 for s in SEEDS]
    rows, pos = [], {}
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for i, (info, p) in enumerate(ex.map(one, tasks, chunksize=4)):
            rows.append(info)
            pos[f"{info['arm']}|{info['year']}|{info['l2']}|{info['seed']}"] = p
            if i % 48 == 47:
                print(f"{i + 1}/{len(tasks)} fits, {time.time() - t0:.0f} s", flush=True)
    for a in arms:
        json.dump([r for r in rows if r["arm"] == a], open(data.HERE / f"out/fits_{a}{tag}.json", "w"))
        np.savez_compressed(data.CACHE / f"pos_{a}{tag}.npz", **{k: v for k, v in pos.items() if k.startswith(a + "|")})
    print(f"done, {time.time() - t0:.0f} s", flush=True)
