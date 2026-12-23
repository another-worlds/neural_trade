"""timing_null_s1, N4 of the addendum: the shifts of run.py with the mean return as the score. python run_mean.py -> prints, out/report_mean.json"""
import json

import numpy as np
from run import ARMS, HERE, MIN_SHIFT, B, H, W, band, data, ensemble, shifted, table


def judge(p, r):
    m = shifted(table(p, r)).mean(1) * 365.25
    k = m[MIN_SHIFT:len(m) - MIN_SHIFT]
    return dict(mean=float(m[0]), p=float((1 + np.sum(k >= m[0])) / (1 + len(k))), null=[float(x) for x in np.percentile(k, [5, 50, 95])])


if __name__ == "__main__":
    z = np.load(HERE.parent / "slow_money_s1/out_rules_pos.npz")
    P = {k: z[k].astype(float) for k in ("hold @0.4", "manual search, best 1", "manual search, best 5", "manual search, best 20")}
    P.update({a: data.to_bars(H, B, band(ensemble(a)[0])) for a in ARMS})
    late, out = W & (B["year"] >= 2022), dict(rows={})
    for k, p in P.items():
        a, b = judge(p[W], B["r"][W]), judge(p[late], B["r"][late])
        out["rows"][k] = dict(all=a, since_2022=b)
        print(f"{k:24s} mean return a year {a['mean']:+.1%}, random moments {a['null'][1]:+.1%} [{a['null'][0]:+.1%}, {a['null'][2]:+.1%}], p {a['p']:.4f} | since 2022 {b['mean']:+.1%}, random {b['null'][1]:+.1%}, p {b['p']:.4f}")
    p4 = out["rows"]["prodf"]["all"]["p"]
    out["N4"] = dict(p=p4, passed=p4 < .025)
    print(f"N4 prodf: p {p4:.4f} {'PASSES' if p4 < .025 else 'fails'}")
    json.dump(out, open(HERE / "out/report_mean.json", "w"), indent=1)
