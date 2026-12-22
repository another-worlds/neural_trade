"""Plan files of deep_history_s1. python plans.py dev|walk|transfer -> plans/<name>.json"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = "D:/Разобрать/nt/nt_hyp_data/deep/runs"
m = lambda s: int(pd.Timestamp(s).value // 60_000_000_000)  # noqa: E731
DAY = 1440


def job(key, tower, arm, seed, train, val, tests, **kw):
    n = train[2] - train[1]
    d = dict(key=key, tower=tower, arm=arm, seed=seed, train=train, val=val, tests=tests, init=None,
             steps=int(min(max(40 * n / 4096, 300), 3000)), lr=5e-3 if arm == "lin" else 1e-3)
    d.update(kw)
    return d


def dev():
    """Development year 2019 (never reported as a result): one size, every arm, to see that the thing trains."""
    J = []
    val, tests = ["bitstamp", m("2018-11-01"), m("2018-12-30")], {"2019": ["bitstamp", m("2019-01-01"), m("2020-01-01"), 5]}
    tr = ["bitstamp", m("2017-01-02"), m("2018-10-31")]
    for tower, arms in (("dir", ("lin", "deep", "sym")), ("var", ("lin", "deep"))):
        for a in arms:
            J.append(job(f"dev_{tower}_{a}", tower, a, 0, tr, val, tests))
    return dict(out=OUT + "/dev", mem_mb=4500, jobs=J)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        (HERE / "plans").mkdir(exist_ok=True)
        p = globals()[name]()
        json.dump(p, open(HERE / "plans" / f"{name}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(name, len(p["jobs"]), "jobs")
