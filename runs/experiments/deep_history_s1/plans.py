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


MIX = dict(steps=800, lr=1e-3, drop=0.3, wd=0.1)          # fixed on the development year (dev2, variant e), see SPEC.md
MAIN = dict(dir="sym", var="mix")                         # the arm of the tests, by validation loss on the development year
YEARS = {2020: "2021-01-01", 2021: "2022-01-01", 2022: "2023-01-01", 2023: "2024-01-01", 2024: "2025-01-01", 2025: "2025-07-20"}


def walk():
    """Test years 2020..2025-07-20 on Bitstamp; 60 validation days before each; everything earlier (or its last D days) trains."""
    J = []
    for y, end in YEARS.items():
        t0 = m(f"{y}-01-01")
        val = ["bitstamp", t0 - 61 * DAY, t0 - DAY]
        tests = {str(y): ["bitstamp", t0, m(end), 5], f"val{y}": ["bitstamp", val[1], val[2], 5]}
        span = lambda d=None: ["bitstamp", m("2017-01-02") if d is None else val[1] - (d + 1) * DAY, val[1] - DAY]  # noqa: E731
        for tower in ("dir", "var"):
            J += [job(f"{y}_{tower}_lin", tower, "lin", 0, span(), val, tests, steps=600),
                  job(f"{y}_{tower}_wide", tower, "wide", 0, span(), val, tests, steps=600, lr=1e-3, wd=0.1)]
            a = MAIN[tower]
            J += [job(f"{y}_{tower}_{a}_s{s}", tower, a, s, span(), val, tests, **MIX) for s in range(3)]
            J += [job(f"{y}_{tower}_{a}{d}_s0", tower, a, 0, span(d), val, tests, **MIX) for d in (365, 90)]
        J.append(job(f"{y}_dir_mix_s0", "dir", "mix", 0, span(), val, tests, **MIX))
    late = lambda k: 3 * any(q in k for q in ("365_", "90_", "dir_mix")) + 2 * k.endswith("_s2") + k.endswith("_s1")  # noqa: E731
    J.sort(key=lambda j: late(j["key"]))                  # every year's first seed before the second, the side questions last
    return dict(out=OUT + "/walk", mem_mb=6000, jobs=J)


def folds():
    """The 14 seen OOS blocks of the Binance file with their own training, validation and calibration blocks (seriesnet_s1/folds.json)."""
    F = json.load(open(HERE.parent / "seriesnet_s1/folds.json", encoding="utf-8"))
    m0 = m("2025-10-01")
    for tag in ("A", "B"):
        for f, b in F[tag].items():
            yield tag, f, {k: ["binance", m0 + b[k][0], m0 + b[k][0] + b[k][1]] for k in ("train", "val", "cal", "oos")}


def transfer():
    """Pretrain on Bitstamp 2017..2025-07-20, then score on the 14 Binance blocks: as it is, tuned on the fold's own 30 days, and
    the same network from scratch on those 30 days."""
    J, val = [], ["bitstamp", m("2025-05-20"), m("2025-07-20")]
    tr, F = ["bitstamp", m("2017-01-02"), m("2025-05-19")], list(folds())
    oos = {f"{t}{f}": [*b["oos"], 1] for t, f, b in F}
    cal = {f"cal{t}{f}": [*b["cal"], 5] for t, f, b in F}                          # one sigma scale per horizon is fitted here
    for tower in ("dir", "var"):
        J += [job(f"pre_{tower}_lin", tower, "lin", 0, tr, val, {**oos, **cal}, steps=600)]
        J += [job(f"pre_{tower}_net_s{s}", tower, MAIN[tower], s, tr, val, {**oos, **cal}, keep=True, **MIX) for s in range(3)]
    for t, f, b in F:
        for tower in ("dir", "var"):
            one = {f"{t}{f}": oos[f"{t}{f}"], f"cal{t}{f}": cal[f"cal{t}{f}"]}
            for s in range(3):
                J.append(job(f"tuned_{tower}_{t}{f}_s{s}", tower, MAIN[tower], s, b["train"], b["val"], one, init=f"pre_{tower}_net_s{s}", **{**MIX, "steps": 200, "lr": MIX["lr"] / 5}))
            J.append(job(f"scratch_{tower}_{t}{f}_s0", tower, MAIN[tower], 0, b["train"], b["val"], one, **{**MIX, "steps": 400}))
    return dict(out=OUT + "/transfer", mem_mb=6000, jobs=J)


def stop():
    """The follow-up of SPEC.md: the walk's direction arms again, and the pretrained ones, stopped by the loss with one free scale per horizon."""
    J = [dict(j, stop="scaled", key=j["key"].replace("_dir_", "_dirS_")) for j in walk()["jobs"] if j["tower"] == "dir" and j["key"].split("_dir_")[1] in ("lin", "sym_s0", "sym_s1")]
    P = [dict(j, stop="scaled", key=j["key"].replace("_dir_", "_dirS_"), keep=False) for j in transfer()["jobs"] if j["key"] in ("pre_dir_lin", "pre_dir_net_s0", "pre_dir_net_s1")]
    J.sort(key=lambda j: j["key"].endswith("_s1"))
    return dict(out=OUT + "/stop", mem_mb=6000, jobs=[j for j in J if j["key"][-3:] != "_s1"] + P[:2] + [j for j in J if j["key"][-3:] == "_s1"] + P[2:])


def transfer_size():
    """The rest of the transfer without its direction jobs (SPEC.md, "The transfer, cut"): finished jobs are skipped by done.jsonl."""
    p = transfer()
    return dict(p, jobs=[j for j in p["jobs"] if j["tower"] == "var" and (j["key"].startswith("pre_") or j["seed"] == 0)])


if __name__ == "__main__":
    for name in sys.argv[1:]:
        (HERE / "plans").mkdir(exist_ok=True)
        p = globals()[name]()
        json.dump(p, open(HERE / "plans" / f"{name}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(name, len(p["jobs"]), "jobs")
