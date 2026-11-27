"""Monthly zero-volume share, unchanged-close share and contrarian AUC (h15, k10) on the long file, 2022-06..2025-07-20,
plus Binance 2025-10..2026-09 monthly for comparison. Noise: binomial-like SE of AUC = sqrt(AUC(1-AUC)/n)*~1 (n non-overlapping)."""
import json
import numpy as np
import pandas as pd

R = "D:/Разобрать/nt/"
OUT = R + "acc_scratch/provenance/"


def load(path):
    df = pd.read_csv(path)
    df["ts"] = pd.to_datetime(df["timestamp"])
    return df.drop(columns=["timestamp"]).set_index("ts")


def auc(score, y):
    r = pd.Series(score).rank().to_numpy()
    n1 = float(y.sum())
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def stats(g, h=15, k=10):
    c = np.log(g["close"].to_numpy(float))
    fut = np.r_[c[h:] - c[:-h], [np.nan] * h]
    past = np.r_[[np.nan] * k, c[k:] - c[:-k]]
    idx = np.arange(60, len(c) - h, h)
    f, p = fut[idx], past[idx]
    m = (f != 0) & ~np.isnan(p)
    a = auc(-p[m], (f[m] > 0).astype(int))
    n = int(m.sum())
    return {"zero_vol": round(float((g["volume"] == 0).mean()), 4),
            "unch_close": round(float((g["close"].diff() == 0).mean()), 4),
            "auc_h15_k10": round(float(a), 4), "se": round(float(np.sqrt(1 / (12 * n)) * 2), 4), "n": n}


L = load(R + "neural_trade/Bitcoin_BTCUSDT.csv")
L = L[(L.index >= "2022-06-01") & (L.index < "2025-07-21")]
B = load(R + "nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv")
B = B[B.index < "2026-10-01"]
res = {"long": {}, "binance": {}}
for m, g in L.groupby(L.index.to_period("M")):
    if str(m) == "2024-09":
        res["long"]["2024-09a"] = stats(g[g.index < "2024-09-13 08:00"])
        res["long"]["2024-09b"] = stats(g[g.index >= "2024-09-13 08:01"])
        continue
    res["long"][str(m)] = stats(g)
for m, g in B.groupby(B.index.to_period("M")):
    res["binance"][str(m)] = stats(g)
# zero-volume share in the 2 weeks before/after the splice
res["splice_2w"] = {"before": stats(L.loc["2024-08-30":"2024-09-13 07:59"]), "after": stats(L.loc["2024-09-13 08:01":"2024-09-27"])}
for k, v in res.items():
    print(k)
    for kk, x in v.items():
        print(" ", kk, x)
json.dump(res, open(OUT + "monthly.json", "w"), indent=1)
