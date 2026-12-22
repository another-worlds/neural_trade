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


def dev2():
    """Development year 2019 (never reported as a result): step count, learning rate and size of the mixer, the odd arm."""
    val, tests = ["bitstamp", m("2018-11-01"), m("2018-12-30")], {"2019": ["bitstamp", m("2019-01-01"), m("2020-01-01"), 5]}
    tr = ["bitstamp", m("2017-01-02"), m("2018-10-31")]
    J = [job("dir_lin", "dir", "lin", 0, tr, val, tests, steps=600)]
    for tag, kw in (("a", dict(steps=800)), ("b", dict(steps=800, lr=3e-4)), ("c", dict(steps=800, lr=3e-3)), ("d", dict(steps=800, width=96, depth=3)),
                    ("e", dict(steps=800, drop=0.3, wd=0.1)), ("f", dict(steps=2500))):
        J.append(job(f"dir_mix_{tag}", "dir", "mix", 0, tr, val, tests, **kw))
    J.append(job("dir_sym", "dir", "sym", 0, tr, val, tests, steps=800))
    J += [job("var_lin", "var", "lin", 0, tr, val, tests, steps=600), job("var_mix_a", "var", "mix", 0, tr, val, tests, steps=800),
          job("var_mix_b", "var", "mix", 0, tr, val, tests, steps=800, lr=3e-4)]
    return dict(out=OUT + "/dev2", mem_mb=6000, jobs=J)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        (HERE / "plans").mkdir(exist_ok=True)
        p = globals()[name]()
        json.dump(p, open(HERE / "plans" / f"{name}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(name, len(p["jobs"]), "jobs")
