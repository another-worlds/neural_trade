"""later_move_s2: the market folder with the later move, and the plan for deep_history_s1/deep.py. python plan.py -> plan.json"""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(EXP / "deep_history_s1"), str(EXP / "delay_s1"), str(EXP / "seriesnet_s1")]
from plans import MIX, job, m  # noqa: E402

DATA, OUT, H = Path("D:/Разобрать/nt/nt_hyp_data/deep"), Path("D:/Разобрать/nt/nt_hyp_data/deep/runs/later"), (10, 15, 20, 60, 240)


def market():
    """bitstamp_later: every array of ``bitstamp`` as a hard link, but the move starts one minute later."""
    a, b = DATA / "bitstamp", DATA / "bitstamp_later"
    b.mkdir(exist_ok=True)
    for f in a.glob("*.npy"):
        if f.stem not in ("fut", "ok", "futrv") and not (b / f.name).exists():
            os.link(f, b / f.name)
    c, ok, old = np.load(a / "close.npy"), np.load(a / "ok.npy"), np.load(a / "fut.npy", mmap_mode="r")
    n, fut = len(c), np.full((len(c), len(H)), np.nan, np.float32)
    for j, h in enumerate(H):
        fut[:n - h - 1, j] = c[h + 1:] / c[1:n - h] - 1.0
    ok[-242:] = False
    assert np.array_equal(fut[:n - 300], np.asarray(old[1:n - 299])), "the later move of a minute is today's move of the next one"
    assert np.isfinite(fut[ok]).all()
    np.save(b / "fut.npy", fut)
    np.save(b / "ok.npy", ok)
    if not (b / "futrv.npy").exists():
        os.link(a / "futrv.npy", b / "futrv.npy")                            # read by the size tower only


def main():
    import importlib.util
    s = importlib.util.spec_from_file_location("har_plus_run", EXP / "har_plus_s1/run.py")
    HP = importlib.util.module_from_spec(s)
    s.loader.exec_module(HP)
    market()
    m0, N = m("2025-10-01"), 14851
    J = HP.blocks()[0]
    for k, x in J:
        assert all(m0 + x + N <= m(a) or m0 + x >= m(b) for a, b in HP.CLOSED), k
    span = lambda name: (([name, m("2017-01-02"), m("2025-05-19")]), [name, m("2025-05-20"), m("2025-07-20")])  # noqa: E731
    tests = {k: ["binance", m0 + x, m0 + x + N, 1] for k, x in J}
    tests["val"] = ["bitstamp", m("2025-05-20"), m("2025-07-20"), 5]
    (OUT / "weights").mkdir(parents=True, exist_ok=True)
    jobs = []
    for x in range(5):
        jobs.append(job(f"later_s{x}", "dir", "sym", x, *span("bitstamp_later"), tests, keep=True, stop="scaled", **MIX))
        if x < 3:
            shutil.copy(DATA / f"runs/unseen/weights/dir_net_s{x}.npz", OUT / "weights")
            jobs.append(job(f"today_s{x}", "dir", "sym", x, *span("bitstamp"), tests, stop="scaled", init=f"dir_net_s{x}", **{**MIX, "steps": 0}))
        else:
            jobs.append(job(f"today_s{x}", "dir", "sym", x, *span("bitstamp"), tests, keep=True, stop="scaled", **MIX))
    json.dump(dict(out=str(OUT).replace("\\", "/"), mem_mb=6000, jobs=jobs), open(HERE / "plan.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(len(jobs), "jobs,", len(J), "blocks")


if __name__ == "__main__":
    main()
