"""direction_formula_s1, beside its rules: does it matter that minutes of the five closed Binance blocks (question B) are in the training history of blocks that come after them?
python closed.py -> prints, out/closed.json: the 23 Binance blocks once more, the formula trained without any minute whose answer or whose call lies in a closed block. Nothing in a closed block is scored."""
import json

import direction_formula as F
import run as Q                                                            # sets the number of threads before numpy is loaded
import numpy as np

CLOSED = (("2025-12-17T21:41", "2025-12-28T05:11"), ("2026-06-21T12:59", "2026-07-01T20:29"), ("2026-07-22T11:32", "2026-08-01T19:02"), ("2026-08-22T10:05", "2026-09-01T17:35"), ("2026-09-22T08:38", "2026-10-13T00:00"))      # the table in RUNBOOK; the last one with the lockbox behind it

if __name__ == "__main__":
    ONE = Q.module(Q.EXP / "one_indicator_s1/run.py", "one_run")
    _, r, p = ONE.ME.setup()
    scale, M, rows = json.load(open(Q.HERE / "scale.json", encoding="utf-8")), {}, {}
    out = {(q["market"], q["block"]): dict(old=q["auc"]) for q in json.load(open(Q.HERE / "out/blocks.json", encoding="utf-8")) if q["market"] == "bin"}
    for m, first in Q.FIRST.items():
        q = [p[f"{m}_{k}"].astype(float) for k in ("open", "high", "low", "close", "volume")]
        minute = int(np.datetime64(first, "m").astype(np.int64)) + np.arange(len(q[3]))
        A, B = F.inputs(*q, minute)
        M[m] = dict(c=q[3], minute=minute, A=A, B=B)
        i = np.arange(Q.WARM, len(q[3]) - 20, Q.STEP)
        y = F.answer(q[3], i)
        k = np.abs(y) > F.MOVE
        rows[m] = i[k], np.sign(y[k]), minute[i[k]]
    i, y, when = rows["bin"]
    shut = np.zeros(len(i), bool)
    for a, b in CLOSED:
        a, b = (int(np.datetime64(x, "m").astype(np.int64)) for x in (a, b))
        shut |= (when + F.WAIT + F.REACH >= a) & (when <= b)
    for name, keep in (("again", ~np.zeros(len(i), bool)), ("without", ~shut)):
        R, f, used = dict(bit=rows["bit"], bin=(i[keep], y[keep], when[keep])), F.Formula(scale), dict(bit=0, bin=0)
        for k, s in sorted(r.C.blocks()[0], key=lambda q: q[1]):
            q, te = M["bin"], np.arange(s, s + Q.OOS)
            now = int(q["minute"][s]) - F.DAY
            for n in ("bit", "bin"):
                a, b, w = R[n]
                e = int(np.searchsorted(w, now - F.WAIT - F.REACH, "right"))
                j = slice(used[n], e)
                f.learn(M[n]["A"][a[j]], M[n]["B"][a[j]], b[j], w[j], now)
                used[n] = max(e, used[n])
            z = f.score(q["A"][te], q["B"][te])
            out["bin", k][name] = [float(np.mean([Q.auc(F.answer(q["c"], te, h, t), z) for h in F.HORIZONS])) for t in (0, 1)]
            out["bin", k][f"{name}, minutes of Binance"] = used["bin"]
    d = lambda a, b: np.array([[q[a][t] - q[b][t] for t in (0, 1)] for q in out.values()])  # noqa: E731
    print(f"check: the 23 blocks again, largest difference {np.abs(d('again', 'old')).max():.1e}; {int(shut.sum())} of {len(i)} training minutes of Binance left out")
    x = d("without", "old")
    print(f"AUC without the closed blocks - with them: mean {x[:, 0].mean():+.5f} today and {x[:, 1].mean():+.5f} later, largest {np.abs(x).max():.5f}")
    print("levels", *(f"{n} {np.mean([q[n][0] for q in out.values()]):.4f}" for n in ("old", "without")))
    json.dump({k: q for (_, k), q in out.items()}, open(Q.HERE / "out/closed.json", "w", encoding="utf-8", newline="\n"), indent=0)
