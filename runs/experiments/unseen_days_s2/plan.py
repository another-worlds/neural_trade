"""unseen_days_s2: the blocks, and the plan for deep_history_s1/deep.py. python plan.py -> plan.json (and copies the stored size networks)"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "deep_history_s1"))
from plans import MIX, job, m  # noqa: E402

RUNS = Path("D:/Разобрать/nt/nt_hyp_data/deep/runs")
OUT, N, M0 = RUNS / "unseen", 14851, m("2025-10-01")
BLOCKS = {f"E{i}": 110640 - (4 - i) * N for i in range(4)}                       # end 2025-12-16 20:00, four hours before the first closed day
BLOCKS.update({f"G-{10 - k}": 127032 + 44553 * k for k in range(9)})             # the OOS blocks of acc_recheck_v1's grid
CLOSED = [("2025-12-17", "2025-12-29"), ("2026-06-21", "2026-07-02"), ("2026-07-22", "2026-08-02"), ("2026-08-22", "2026-09-02"), ("2026-09-22", "2026-10-13")]
SCORED = [(("2025-12-17T21:41", "2025-12-28T05:12")), ("2026-06-21T12:59", "2026-07-01T20:30"), ("2026-07-22T11:32", "2026-08-01T19:03"), ("2026-08-22T10:05", "2026-09-01T17:36"),
          ("2026-09-22T08:38", "2026-10-13T00:00")]                               # the closed blocks to the minute


def main():
    for k, s in BLOCKS.items():
        for a, b in SCORED:
            assert M0 + s + N <= m(a) or M0 + s >= m(b), f"{k} touches a closed block"
    tests = {}
    for k, s in BLOCKS.items():
        tests[k] = ["binance", M0 + s, M0 + s + N, 1]
        tests[f"cal{k}"] = ["binance", M0 + s - 30079, M0 + s - 79, 5]
    tr, val = ["bitstamp", m("2017-01-02"), m("2025-05-19")], ["bitstamp", m("2025-05-20"), m("2025-07-20")]
    J = [job("dir_net_s0", "dir", "sym", 0, tr, val, tests, keep=True, stop="scaled", **MIX)]
    J += [job("dir_lin", "dir", "lin", 0, tr, val, tests, steps=600, stop="scaled")]
    J += [job(f"var_net_s{s}", "var", "mix", s, tr, val, tests, **{**MIX, "steps": 0}, init=f"pre_var_net_s{s}") for s in range(3)]
    J += [job(f"dir_net_s{s}", "dir", "sym", s, tr, val, tests, keep=True, stop="scaled", **MIX) for s in (1, 2)]
    (OUT / "weights").mkdir(parents=True, exist_ok=True)
    for s in range(3):
        shutil.copy(RUNS / f"transfer/weights/pre_var_net_s{s}.npz", OUT / "weights")
    json.dump(dict(out=str(OUT).replace("\\", "/"), mem_mb=6000, jobs=J), open(HERE / "plan.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(len(J), "jobs;", {k: (s, str(__import__("pandas").Timestamp((M0 + s) * 60, unit="s"))) for k, s in BLOCKS.items()})


if __name__ == "__main__":
    main()
