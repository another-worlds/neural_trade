"""Summaries of the monthly tables: month-mean with a t interval over months (the month is the unit, D-046)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

out = Path(sys.argv[1])
lines = []


def tci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    q = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
    return m, m - q * se, m + q * se, n


for ds in ("binance", "long"):
    fa, fh = out / f"{ds}_auc_monthly.csv", out / f"{ds}_har_monthly.csv"
    if not fa.exists():
        continue
    A = pd.read_csv(fa)
    H = pd.read_csv(fh)
    lines.append(f"\n==================== {ds} ====================")
    # restrict K comparisons to common months (K=3 months) for apples to apples
    for K in (1, 3):
        sub = A[A.K == K]
        if K == 1:
            months3 = sorted(A[A.K == 3].month.unique())
        lines.append(f"\n--- direction AUC, K={K} months train; month-mean [t95 over months] (n months); "
                     f"pooled months-above-0.5 ---")
        g = []
        for (lab, fs, h), d in sub.groupby(["label", "fs", "h"]):
            m, lo, hi, n = tci(d.auc)
            sig = int(((d.ci_lo > 0.5)).sum())
            sigl = int(((d.ci_hi < 0.5)).sum())
            g.append(dict(label=lab, fs=fs, h=h, mean=m, lo=lo, hi=hi, n=n, months_ci_above=sig,
                          months_ci_below=sigl, mean_boot_sd=d.boot_sd.mean(), auc_train=d.auc_train.mean(),
                          dbrier=(d.brier - d.brier_prior).mean()))
        g = pd.DataFrame(g)
        lines.append(g.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    # same-month comparison K1 vs K3 on K3 months
    lines.append("\n--- K=1 vs K=3 on the K=3 months (paired over months), close label ---")
    m3 = A[A.K == 3].month.unique()
    for fs in ("lags", "ind"):
        for h in sorted(A.h.unique()):
            a1 = A[(A.K == 1) & (A.fs == fs) & (A.h == h) & (A.label == "close") & A.month.isin(m3)].set_index("month").auc
            a3 = A[(A.K == 3) & (A.fs == fs) & (A.h == h) & (A.label == "close")].set_index("month").auc
            d = (a3 - a1).dropna()
            m, lo, hi, n = tci(d)
            lines.append(f"{fs:5s} h{h:<3d} K3-K1 {m:+.4f} [{lo:+.4f},{hi:+.4f}] n={n}")
    # ind vs lags paired
    lines.append("\n--- ind minus lags (paired over months), K=3 ---")
    for lab in ("close", "nextopen", "close_db5"):
        for h in sorted(A.h.unique()):
            a1 = A[(A.K == 3) & (A.fs == "lags") & (A.h == h) & (A.label == lab)].set_index("month").auc
            a2 = A[(A.K == 3) & (A.fs == "ind") & (A.h == h) & (A.label == lab)].set_index("month").auc
            d = (a2 - a1).dropna()
            if len(d) < 2:
                continue
            m, lo, hi, n = tci(d)
            lines.append(f"{lab:9s} h{h:<3d} ind-lags {m:+.4f} [{lo:+.4f},{hi:+.4f}] n={n}")
    # close vs nextopen paired
    lines.append("\n--- nextopen minus close (paired over months), K=3 ---")
    for fs in ("lags", "ind"):
        for h in sorted(A.h.unique()):
            a1 = A[(A.K == 3) & (A.fs == fs) & (A.h == h) & (A.label == "close")].set_index("month").auc
            a2 = A[(A.K == 3) & (A.fs == fs) & (A.h == h) & (A.label == "nextopen")].set_index("month").auc
            d = (a2 - a1).dropna()
            m, lo, hi, n = tci(d)
            lines.append(f"{fs:5s} h{h:<3d} nextopen-close {m:+.4f} [{lo:+.4f},{hi:+.4f}] n={n}")
    # monthly table (K=3, close, both fs) for h 10/15/20
    for K in (1, 3):
        lines.append(f"\n--- monthly AUC table K={K}, close label: fs/h -> auc [boot95] ---")
        piv = A[(A.K == K) & (A.label == "close") & A.h.isin([1, 10, 15, 20, 60])].copy()
        piv["cell"] = piv.apply(lambda r: f"{r.auc:.3f}[{r.ci_lo:.3f},{r.ci_hi:.3f}]", axis=1)
        piv["col"] = piv.fs + "_h" + piv.h.astype(str)
        lines.append(piv.pivot(index="month", columns="col", values="cell").to_string())
    # HAR
    for K in (1, 3):
        sub = H[H.K == K]
        lines.append(f"\n--- magnitude K={K}: month-mean [t95] ---")
        g = []
        for h, d in sub.groupby("h"):
            r = dict(h=h, n=len(d))
            for c in ("sp_har_abs", "sp_trail_abs", "sp_har_frv", "sp_trail_frv", "dqlike", "dqlike_frv"):
                m, lo, hi, n = tci(d[c])
                r[c] = f"{m:+.4f}[{lo:+.4f},{hi:+.4f}]"
            r["sp_boot_sd"] = f"{d.sp_har_boot_sd.mean():.4f}"
            dd = d.sp_har_abs - d.sp_trail_abs
            m, lo, hi, n = tci(dd)
            r["sp_har-trail"] = f"{m:+.4f}[{lo:+.4f},{hi:+.4f}]"
            g.append(r)
        lines.append(pd.DataFrame(g).to_string(index=False))
    lines.append("\n--- monthly HAR Spearman(|move|) K=1 [boot95] ---")
    piv = H[(H.K == 1) & H.h.isin([1, 10, 15, 20, 60])].copy()
    piv["cell"] = piv.apply(lambda r: f"{r.sp_har_abs:.3f}[{r.sp_har_ci_lo:.3f},{r.sp_har_ci_hi:.3f}]", axis=1)
    lines.append(piv.pivot(index="month", columns="h", values="cell").to_string())

txt = "\n".join(lines)
(out / "summary.txt").write_text(txt, encoding="utf-8")
print(txt)
