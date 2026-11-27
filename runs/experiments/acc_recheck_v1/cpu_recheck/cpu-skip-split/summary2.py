"""Extra paired contrasts: cal-refit minus total (B dev and S), S seed-0-only deep minus baselines, S cal-refit minus lr13,
and the within-fold seed variance share removed by the cal refit."""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
rows = json.load(open(HERE / "split_cells.json"))
H = ["h0", "h1", "h2"]
lines = []


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    m, sd = x.mean(), x.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    t = m / (sd / math.sqrt(n))
    return "%+.4f [%+.4f, %+.4f] (t %.2f, %d df, p %.3f)" % (m, m - half, m + half, t, n - 1, 2 * stats.t.sf(abs(t), n - 1))


def P(s):
    lines.append(s)
    print(s)


Bd = sorted([r for r in rows if r["group"] == "B" and r["fold"] != -1], key=lambda r: r["fold"])
S = [r for r in rows if r["group"] == "S"]
folds = sorted({r["fold"] for r in S})
for h in H:
    g = lambda k: np.array([r["h"][h][k] for r in Bd])  # noqa: E731
    P(f"B {h}: cal_refit - total {tci(g('auc_cal_refit') - g('auc_total'))}; cal_refit - contrarian {tci(g('auc_cal_refit') - g('auc_contrarian'))}")

    def M(k):
        return np.array([[next(r for r in S if r["fold"] == f and r["seed"] == s)["h"][h][k] for s in (0, 1, 2)] for f in folds])
    tot, dp, cr, lr, co, sk = (M(k) for k in ("auc_total", "auc_deep", "auc_cal_refit", "auc_lr13", "auc_contrarian", "auc_skip"))
    P(f"S {h}: cal_refit - total (fold means of 3 seeds) {tci((cr - tot).mean(1))}; cal_refit - lr13 {tci((cr - lr).mean(1))}")
    P(f"S {h}: seed 0 only: deep - lr13 {tci(dp[:, 0] - lr[:, 0])}; deep - contrarian {tci(dp[:, 0] - co[:, 0])}; deep - total {tci(dp[:, 0] - tot[:, 0])}")
    P(f"S {h}: seeds 1-2 (034e70ee) only: deep - lr13 {tci((dp[:, 1:] - lr[:, 1:]).mean(1))}; skip AUC mean {sk[:, 1:].mean():.4f}")
    vt = np.mean(tot.var(1, ddof=1))
    vc = np.mean(cr.var(1, ddof=1))
    P(f"S {h}: within-fold seed variance of AUC: total {vt:.2e} (sd {math.sqrt(vt):.4f}), cal-refit {vc:.2e} (sd {math.sqrt(vc):.4f}); share removed {1 - vc / vt:+.2f}")
    # per seed: |skip AUC - 0.5| vs |total - deep|
    coefs = M("cal_refit_coef_skip"), M("cal_refit_coef_deep")
    P(f"S {h}: cal-refit coef skip by seed {np.round(coefs[0].mean(0), 3).tolist()}, deep by seed {np.round(coefs[1].mean(0), 3).tolist()}")
(HERE / "summary2.txt").write_text("\n".join(lines), encoding="utf-8")
