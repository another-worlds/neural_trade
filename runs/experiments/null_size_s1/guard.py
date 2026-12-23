"""null_size_s1, after the results, asked for by the independent check: what does a higher line of the guard-rail cost in real edges missed? The default strategy; five blocks with one
random market each, an edge of d bps per trade added; the guard-rail passes when the mean rank over the five blocks is at least the line. The rank with an edge needs the whole distribution of
the 100 random runs, of which only the 5% line is stored: it is taken as normal around zero with that line. How good that is: the mean absolute error of the rank without an edge.
python guard.py -> prints, out/guard.json"""
import json

import numpy as np
from report import B, HERE, N, table
from scipy.stats import norm

YEAR, EDGES, LINES = 525_600, (0, .5, 1, 2, 4), (50, 60, 70, 75, 80)
if __name__ == "__main__":
    name, z = "calibrated_quantile", norm.ppf(.95)
    n, sd, bars = (table(name, None, k) for k in ("n", "sd", "bars"))
    own = dict(ret=np.log1p(table(name, "0", "ret")), sharpe=table(name, "0", "sharpe"))
    line = dict(ret=np.log1p(table(name, "0", "line_ret")), sharpe=table(name, "0", "line_sharpe"))
    gain = dict(ret=n * 1e-4, sharpe=n * 1e-4 / bars / sd * YEAR ** .5)                              # one basis point per trade
    g = np.random.default_rng(3)
    at = g.integers(0, len(B), (20000, 5)), g.integers(0, N, (20000, 5))
    out = {}
    for s, say in (("ret", "return"), ("sharpe", "Sharpe ratio before costs")):
        true = 100 * (1 - table(name, "0", f"p_{s}")) * 101 / 100
        rank = {d: 100 * norm.cdf((own[s] + d * gain[s]) / (line[s] / z)) for d in EDGES}
        out[say] = dict(error=float(np.abs(rank[0] - true).mean()), passes={str(c): {str(d): float((rank[d][at].mean(1) >= c).mean()) for d in EDGES} for c in LINES},
                        exact_without_an_edge={str(c): float((true[at].mean(1) >= c).mean()) for c in LINES})
        print(f"rank by {say}: the normal form is off by {out[say]['error']:.1f} ranks on average")
        for c in LINES:
            print(f"  line {c}: without skill {out[say]['exact_without_an_edge'][str(c)]:.1%} pass (normal form {out[say]['passes'][str(c)]['0']:.1%}); with an edge per trade of " + ", ".join(f"{d} bps {out[say]['passes'][str(c)][str(d)]:.0%}" for d in EDGES[1:]))
    json.dump(out, open(HERE / "out/guard.json", "w"), indent=1)
