"""Direction 'skill' of the naive contrarian rule (score = -trailing k-bar return) by period and fold: AUC for
sign(c_{t+h} - c_t), h in {10,15,20}; non-overlapping decision bars (step h); noise = day-block bootstrap.
Long-file bars after 2025-07-20 are not used."""
import json
import numpy as np
import pandas as pd

R = "D:/Разобрать/nt/"
OUT = R + "acc_scratch/provenance/"
rng = np.random.default_rng(0)


def load(path):
    df = pd.read_csv(path)
    tcol = "timestamp" if "timestamp" in df.columns else "datetime"
    df["ts"] = pd.to_datetime(df[tcol].astype(str).str.replace("+00:00", "", regex=False))
    return df.drop(columns=[tcol]).set_index("ts")


L = load(R + "neural_trade/Bitcoin_BTCUSDT.csv")
L = L[L.index < "2025-07-21"]
B6 = load(R + "nt_fwd_data/BTCUSDT_1m_2025-06.csv")
B10 = load(R + "nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv")
B10 = B10[B10.index < "2026-10-01"]
BC = load(R + "neural_trade/binance_btcusdt_1min_ccxt.csv")


def auc(score, y):
    # Mann-Whitney AUC with ties = 0.5
    r = pd.Series(score).rank().to_numpy()
    n1 = float(y.sum())
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def skill(df, ks=(1, 5, 10, 30), hs=(10, 15, 20), nboot=300):
    c = np.log(df["close"].to_numpy(float))
    day = df.index.floor("D").to_numpy()
    out = {}
    for h in hs:
        fut = np.r_[c[h:] - c[:-h], [np.nan] * h]
        for k in ks:
            past = np.r_[[np.nan] * k, c[k:] - c[:-k]]
            idx = np.arange(max(k, 60), len(c) - h, h)
            f, p, d = fut[idx], past[idx], day[idx]
            m = (f != 0) & ~np.isnan(f) & ~np.isnan(p)
            f, p, d = f[m], p[m], d[m]
            y = (f > 0).astype(int)
            a = auc(-p, y)
            # day-block bootstrap
            ud, inv = np.unique(d, return_inverse=True)
            groups = [np.where(inv == i)[0] for i in range(len(ud))]
            bs = []
            for _ in range(nboot):
                pick = rng.integers(0, len(ud), len(ud))
                ii = np.concatenate([groups[i] for i in pick])
                bs.append(auc(-p[ii], y[ii]))
            out[f"h{h}_k{k}"] = {"auc_contrarian": round(float(a), 4), "se_dayboot": round(float(np.std(bs)), 4),
                                 "n": int(len(y)), "zero_future_share": round(float(1 - m.mean()), 4)}
    return out


periods = {
    "long_2017-2020": L.loc["2017":"2020"],
    "long_2021-2022-08-09": L.loc["2021":"2022-08-09"],
    "long_2022-08-11..2022-12": L.loc["2022-08-11":"2022-12-31"],
    "long_2023": L.loc["2023"],
    "long_2024-01..09-12": L.loc["2024-01-01":"2024-09-12"],
    "long_2024-09-14..2025-07-20": L.loc["2024-09-14":"2025-07-20"],
    "long_2025-06": L.loc["2025-06"],
    "binance_2025-06": B6,
    "binance_2025-10..2026-09": B10,
    "binance_ccxt_repo": BC,
}
lay = json.load(open(OUT + "layouts.json"))
for f in lay["capacity_v1"]["folds"]:
    if f["fold_index"] in (-96, -95, -94, -93, -92):
        periods[f"capacity_v1_f{f['fold_index']}_test"] = L.loc[f["test_first"]:f["test_last"]]
periods["capacity_v1_judgement_pooled"] = L.loc["2023-01-13 02:42":"2023-03-05 16:16"]
periods["loss_prune_v1_judgement_pooled"] = L.loc["2023-12-08 14:48":"2024-03-02 07:17"]
res = {}
for k, v in periods.items():
    small = len(v) < 100000
    res[k] = skill(v, ks=(1, 5, 10, 30), hs=(10, 15, 20), nboot=300 if small else 100)
    print(k, res[k]["h15_k10"], res[k]["h15_k1"], flush=True)
json.dump(res, open(OUT + "stats3.json", "w"), indent=1)
print("done")
