import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

out = Path(sys.argv[1])
L = []


def tci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(0.975, n - 1)
    return f"{m:+.4f}[{m - q * se:+.4f},{m + q * se:+.4f}]"


for ds in ("binance", "long"):
    L.append(f"\n================ {ds} ================")
    U = pd.read_csv(out / f"{ds}_diag_uni.csv")
    U["dev"] = U.auc - 0.5
    piv = U.groupby(["feat", "h"]).dev.apply(tci).unstack()
    L.append("univariate AUC-0.5 of the raw feature (positive = higher feature -> up), month-mean [t95]")
    L.append(piv.to_string())
    C = pd.read_csv(out / f"{ds}_diag_coef.csv")
    for mdl, d in C.groupby("model"):
        d = d.drop(columns=["month", "model"]).dropna(axis=1, how="all")
        L.append(f"\nLR standardised coefficients h15 K3 ({mdl}), month-mean [t95]")
        L.append(" ".join(f"{c}={tci(d[c])}" for c in d.columns))
    H = pd.read_csv(out / f"{ds}_diag_hyp.csv")
    L.append("\nhypotheses (close_db5 for h10/15/20, close for h60), K=3: AUC month-mean [t95]; AUC minus lags_lr paired over months [t95];"
             " months with block-bootstrap diff CI above 0 / below 0")
    rows = []
    for (h, mdl), d in H.groupby(["h", "model"]):
        rows.append(dict(h=h, model=mdl, n_months=len(d), auc=tci(d.auc),
                         d_vs_lags=tci(d.d_vs_lags) if mdl != "lags_lr" else "",
                         up=int((d.d_lo > 0).sum()), down=int((d.d_hi < 0).sum()),
                         hgb_iters=int(d.hgb_iters.median()) if mdl == "hgb" else ""))
    L.append(pd.DataFrame(rows).to_string(index=False))
    Q = pd.read_csv(out / f"{ds}_diag_qlike.csv")
    L.append("\nQLIKE HAR minus trailing (both floored at train 1st pct), month-mean [t95]; months CI<0 / CI>0")
    for h, d in Q.groupby("h"):
        L.append(f"h{h}: {tci(d.dqlike_floored)}  below0={int((d.d_hi < 0).sum())} above0={int((d.d_lo > 0).sum())} "
                 f"of {len(d)}; frac trailing floored {d.frac_trail_floored.mean():.3f}; "
                 f"qlike_har {d.qlike_har.mean():.3f} trail {d.qlike_trail.mean():.3f}")
txt = "\n".join(L)
(out / "diag_summary.txt").write_text(txt, encoding="utf-8")
print(txt)
