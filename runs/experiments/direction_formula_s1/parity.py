"""direction_formula_s1, written after F0 had failed and before anything below it was read: where does the difference to length_s1 come from? python parity.py -> prints, out/parity.json

length_s1 lets the memory fade once per block, by the time since the block before; rows that enter with a block enter with weight 1, whatever their age. So the minutes of 2017 to spring 2018, which enter
together with the first block, weigh the same, and more than a true half-life gives them. direction_formula.py weighs every minute by its own age. Here the new build fades as length_s1 did; if the
reason is right, it gives length_s1's AUC."""
import json
import time

import numpy as np

import direction_formula as F
import run as Q


class Steps(F.Formula):
    """The new build with the old fading: a new row enters with weight 1."""

    def learn(self, A, B, sign, minute, now, chunk=20000):
        k = 1.0 if self.now is None else .5 ** ((now - self.now) / F.DAY / self.half)
        self.XX, self.Xy, self.weight, self.now = k * self.XX, k * self.Xy, k * self.weight + len(sign), now
        for i in range(0, len(minute), chunk):
            X = self.columns(A[i:i + chunk], B[i:i + chunk])
            self.XX, self.Xy = self.XX + X.T @ X, self.Xy + X.T @ sign[i:i + chunk]
        self.w = np.linalg.solve(self.XX / self.weight + self.penalty * np.eye(len(self.Xy)), self.Xy / self.weight)


if __name__ == "__main__":
    t0 = time.time()
    ONE = Q.module(Q.EXP / "one_indicator_s1/run.py", "one_run")
    _, r, p = ONE.ME.setup()
    old = json.load(open(Q.EXP / "length_s1/out/blocks.json", encoding="utf-8"))
    col = old["columns"].index("state | half-life 365 | 1.0")
    new = {(q["market"], q["block"]): q for q in json.load(open(Q.HERE / "out/blocks.json", encoding="utf-8"))}
    scale, M, rows = json.load(open(Q.HERE / "scale.json", encoding="utf-8")), {}, {}
    for m, first in Q.FIRST.items():
        q = [p[f"{m}_{k}"].astype(float) for k in ("open", "high", "low", "close", "volume")]
        minute = int(np.datetime64(first, "m").astype(np.int64)) + np.arange(len(q[3]))
        A, B = F.inputs(*q, minute)
        M[m] = dict(c=q[3], minute=minute, A=A, B=B)
        i = np.arange(Q.WARM, len(q[3]) - 20, Q.STEP)
        y = F.answer(q[3], i)
        k = np.abs(y) > F.MOVE
        rows[m] = i[k], np.sign(y[k]), minute[i[k]]
    f, used, out = Steps(scale), dict(bit=0, bin=0), []
    for o in old["blocks"]:
        m, s = o["market"], o["start"]
        q, te = M[m], np.arange(s, s + Q.OOS)
        now = int(q["minute"][s]) - F.DAY
        A, B, y = [], [], []
        for n in ("bit", "bin"):
            i, g, when = rows[n]
            e = max(int(np.searchsorted(when, now - F.WAIT - F.REACH, "right")), used[n])
            j = slice(used[n], e)
            A, B, y, used[n] = A + [M[n]["A"][i[j]]], B + [M[n]["B"][i[j]]], y + [g[j]], e
        f.learn(*(np.concatenate(x) for x in (A, B, y)), np.zeros(sum(map(len, y))), now)
        z = f.score(q["A"][te], q["B"][te])
        a = [float(np.mean([Q.auc(F.answer(q["c"], te, h, w), z) for h in F.HORIZONS])) for w in (0, 1)]
        out.append(dict(market=m, block=o["block"], steps=a, own_age=new[(m, o["block"])]["auc"], length_s1=[o["auc"][w][col] for w in (0, 1)]))
    json.dump(out, open(Q.HERE / "out/parity.json", "w", encoding="utf-8", newline="\n"), indent=0)
    d = lambda a, b, on: np.array([x[a][0] - x[b][0] for x in out if on(x)])  # noqa: E731
    W = {"all 254": lambda x: True, "Bitstamp 30-100": lambda x: x["market"] == "bit" and x["block"] <= 100, "since 2021": lambda x: x["market"] == "bit" and x["block"] > 100, "Binance": lambda x: x["market"] == "bin"}
    for w, on in W.items():
        u, v = d("steps", "length_s1", on), d("own_age", "length_s1", on)
        print(f"{w:16} new build, fading in steps - length_s1: largest {np.abs(u).max():.1e} | new build, own ages - length_s1: mean {v.mean():+.5f}, largest {np.abs(v).max():.4f}")
    for x in sorted(out, key=lambda x: -abs(x["own_age"][0] - x["length_s1"][0]))[:6]:
        print(x["market"], x["block"], " ".join(f"{k} {x[k][0]:.4f}" for k in ("length_s1", "steps", "own_age")))
    print(f"{time.time() - t0:.0f} s")
