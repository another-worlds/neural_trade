"""Diagnostics on top of har_intervals.py (descriptive; no choice made from them):
(1) conditional coverage: top-minus-bottom rv60-tercile coverage per method, paired over dev folds;
(2) width at matched OOS coverage: the HAR interval's multiplier that gives each fold the SAME out-of-sample coverage as
    the stored net_rv interval (an oracle on the OOS block, used only to read width at equal coverage);
(3) coverage noise per fold from n_eff = N // h.
"""
import json
import math

import numpy as np
from scipy import stats

import har_intervals as hi  # noqa: E402  (module-level CSV load; main() not run)
from neural_trade.calibration.conformal import interval_scale
from neural_trade.experiments.scorer import load_block

out = {}
for fold in hi.FOLDS:
    d = hi.cell_dir(fold)
    meta = json.load(open(d / "meta.json"))
    b = meta["blocks"]
    fo, _, xo = load_block(d / "predictions_oos.npz")
    fc, _, xc = load_block(d / "predictions_cal.npz")
    a_o = np.asarray(xo["anchor_bar"], int)
    a_c = np.asarray(xc["anchor_bar"], int)
    a_t = b["train"]["start"] + hi.W + np.arange(b["train"]["n"])
    steps = [int(x) for x in fo.horizon_steps]
    idx_o = a_o[:, None] + np.arange(-hi.W, 1)[None, :]
    urv_o = interval_scale("realized_vol", windows=hi.C[idx_o], horizon_steps=steps)
    rv60 = hi.RV[60][a_o]
    tq = np.digitize(rv60, np.quantile(rv60, [1 / 3, 2 / 3]))
    out[fold] = {}
    for i, h in enumerate(hi.H):
        s = steps[i]
        y_o, y_c = fo.y[:, i], fc.y[:, i]
        mu_o, mu_c = np.asarray(fo.delta[h], float), np.asarray(fc.delta[h], float)
        lo_st, hi_st = (np.asarray(v, float) for v in fo.intervals[h])
        har, _ = hi.fit_har_primary(a_t, s)
        uh_o, uh_c = har(a_o), har(a_c)
        lo_h, hi_h = hi.conformal(y_c, mu_c, uh_c, mu_o, uh_o)
        cov_st = (y_o >= lo_st) & (y_o <= hi_st)
        cov_h = (y_o >= lo_h) & (y_o <= hi_h)
        # matched coverage: half-width multiplier m on the HAR interval so that its OOS coverage equals cov_st.mean()
        half_h = (hi_h - lo_h) / 2
        sc = np.sort(np.abs(y_o - mu_o) / half_h)
        m = float(np.quantile(sc, cov_st.mean()))
        bps = 1e4 / fo.last_close
        w_st = float(np.mean((hi_st - lo_st) * bps))
        w_hm = float(np.mean(2 * m * half_h * bps))
        out[fold][h] = {"spread_rv": float(cov_st[tq == 2].mean() - cov_st[tq == 0].mean()),
                        "spread_har": float(cov_h[tq == 2].mean() - cov_h[tq == 0].mean()),
                        "width_matched_rel": w_hm / w_st - 1, "m": m,
                        "cov_se_neff": math.sqrt(0.09 / (len(y_o) // s))}


def tci(x):
    x = np.asarray(x, float)
    n = len(x)
    mu, sd = x.mean(), x.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return f"{mu:+.4f} [{mu - half:+.4f}, {mu + half:+.4f}]"


L = []
for h in hi.H:
    dv = [out[f][h] for f in hi.DEV]
    L.append(f"{h}: coverage spread (top - bottom rv60 tercile) rv {tci([r['spread_rv'] for r in dv])}  har {tci([r['spread_har'] for r in dv])}"
             f"  har - rv {tci([r['spread_har'] - r['spread_rv'] for r in dv])}")
    L.append(f"    width at matched OOS coverage, har/rv - 1: {tci([r['width_matched_rel'] for r in dv])}  folds narrower "
             f"{np.mean([r['width_matched_rel'] < 0 for r in dv]):.3f}; multiplier m {tci([r['m'] for r in dv])}; "
             f"coverage SE per fold (n_eff) {np.mean([r['cov_se_neff'] for r in dv]):.4f}")
    t = out[-1][h]
    L.append(f"    test fold -1: spread rv {t['spread_rv']:+.4f} har {t['spread_har']:+.4f}; matched width {t['width_matched_rel']:+.4f}")
json.dump(out, open(hi.OUT / "followup.json", "w"), indent=1)
(hi.OUT / "followup.txt").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
