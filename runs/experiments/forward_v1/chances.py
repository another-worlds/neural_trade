"""forward_v1: how often would the rules hold if the lead is what the known blocks show, or half of it? python chances.py -> out/chances.json (decides nothing)
Two ways: normal draws with the mean, the spread and the correlation of the known blocks, and the known blocks themselves drawn again. Today's and the later move of a block stay together; D2 and D3 count only where D1 held, as in the rules."""
import json

import forward as W
import numpy as np
from scipy import stats

DRAWS = 60000


def low(x, level):
    n = x.shape[1]
    return x.mean(1) - stats.t.ppf(.5 + level / 2, n - 1) * x.std(1, ddof=1) / n ** .5


def chances(d, part, normal, g):
    m, shape = d.mean(0), (DRAWS, W.LOOKS[1])
    x = (g.multivariate_normal(m, np.cov(d.T), shape) if normal else d[g.integers(0, len(d), shape)]) - m + m * part
    d1 = (low(x[:, :W.LOOKS[0], :2], .95) > 0).all(1)
    return dict(D1=float(d1.mean()), D2=float((d1 & (low(x[..., :2], .975) >= .005).all(1)).mean()), D3=float((d1 & (low(x[..., 2:], .975) > 0).all(1)).mean()))


def main():
    known, g, out = json.load(open(W.EXP / "auc_fair_s1/out/formula.json", encoding="utf-8")), np.random.default_rng(1), {}
    for name, m in (("23 Binance blocks", "bin"), ("160 Bitstamp blocks since 2021", "bit")):
        a, s, r = (np.array([[w[1] for w in q["auc"][k]] for q in known if q["market"] == m]) for k in ("formula", "start", "rsi30"))
        d = np.column_stack([a - s, a - r])
        assert len(d) == int(name.split()[0])
        for way, normal in (("normal", True), ("blocks drawn again", False)):
            for part in (1, .5):
                q = out[f"{name}, {way}, true lead x {part}"] = chances(d, part, normal, g)
                print(f"{name}, {way}, true lead x {part}: " + ", ".join(f"{k} {v:.2f}" for k, v in q.items()))
    json.dump(out, open(W.HERE / "out/chances.json", "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
