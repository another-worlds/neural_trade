"""Direction predictability by base bar size (15m, 1h, 6h, 1d, 1w) on the long file up to 2025-07-20, with ONE method:
walk-forward logistic regression on scale-free features of past bars; next-bar direction (h = 1 bar, no overlap);
test blocks never overlap; reports fold-mean AUC with a t interval, the 'always up' accuracy, the model accuracy and
the noise band. CPU, minutes. Also a 4-bar horizon (overlapping, n_eff = N // 4) for context."""
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
REPO_ROOT = _HERE.parents[3]          # docs/presentation/strategy_vision/scripts -> repo root
DATA_DIR = _HERE.parent / "data"     # outputs live next to the page builder
import json, sys, io
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy import stats
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

raw = pd.read_csv(str(REPO_ROOT / "Bitcoin_BTCUSDT.csv"),
                  usecols=["timestamp", "open", "high", "low", "close", "volume"], parse_dates=["timestamp"])
raw = raw[raw["timestamp"] <= "2025-07-20"].set_index("timestamp").sort_index()

def bars(rule):
    o = raw["open"].resample(rule).first(); h = raw["high"].resample(rule).max()
    l = raw["low"].resample(rule).min(); c = raw["close"].resample(rule).last()
    v = raw["volume"].resample(rule).sum()
    df = pd.DataFrame({"o": o, "h": h, "l": l, "c": c, "v": v}).dropna()
    return df

def features(df):
    lc = np.log(df["c"])
    r1 = lc.diff()
    vol = r1.rolling(20).std()
    f = pd.DataFrame(index=df.index)
    for k in (1, 2, 4, 8, 16, 32):
        f[f"ret{k}"] = (lc - lc.shift(k)) / (vol * np.sqrt(k))
    delta = df["c"].diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi14"] = (100 - 100 / (1 + up / dn)) / 50 - 1
    for n in (20, 50):
        f[f"ma{n}"] = (lc - lc.rolling(n).mean()) / (vol * np.sqrt(n))
    f["range"] = np.log(df["h"] / df["l"]) / vol
    f["vol_ratio"] = np.log(vol / vol.rolling(100).mean())
    f["vz"] = (np.log1p(df["v"]) - np.log1p(df["v"]).rolling(50).mean()) / np.log1p(df["v"]).rolling(50).std()
    return f.replace([np.inf, -np.inf], np.nan)

SETUPS = {  # rule: (train span, test span)
    "15min": ("15min", pd.DateOffset(days=365), pd.DateOffset(months=3)),
    "1h": ("1h", pd.DateOffset(days=730), pd.DateOffset(months=3)),
    "6h": ("6h", pd.DateOffset(days=730), pd.DateOffset(months=6)),
    "1d": ("1D", pd.DateOffset(days=1095), pd.DateOffset(months=6)),
    "1w": ("1W", pd.DateOffset(days=1460), pd.DateOffset(months=12)),
}
out = {}
for name, (rule, train_span, test_span) in SETUPS.items():
    df = bars(rule)
    X = features(df)
    lc = np.log(df["c"])
    res = {"n_bars": int(len(df)), "folds": []}
    for H in (1, 4):
        y = (lc.shift(-H) > lc).astype(float)
        data = X.copy(); data["y"] = y; data = data.iloc[:-H].dropna()
        start = data.index[0] + train_span
        folds = []
        t0 = start
        while t0 + test_span <= data.index[-1] + pd.Timedelta(days=1):
            t1 = t0 + test_span
            tr = data[(data.index >= t0 - train_span) & (data.index < t0 - pd.Timedelta(minutes=1))]
            # purge: drop the last H training bars whose target reaches into the test block
            tr = tr.iloc[:-H] if len(tr) > H else tr
            te = data[(data.index >= t0) & (data.index < t1)]
            if len(tr) > 50 and len(te) > 10 and te["y"].nunique() == 2:
                m = LogisticRegression(C=0.1, max_iter=2000).fit(tr.drop(columns="y"), tr["y"])
                p = m.predict_proba(te.drop(columns="y"))[:, 1]
                folds.append({"start": str(t0.date()), "n": int(len(te)), "auc": float(roc_auc_score(te["y"], p)),
                              "acc": float(((p > 0.5) == (te["y"] > 0.5)).mean()),
                              "up_share": float(te["y"].mean())})
            t0 = t1
        aucs = np.array([f["auc"] for f in folds])
        n_tot = sum(f["n"] for f in folds)
        k = len(aucs)
        half = float(stats.t.ppf(0.975, k - 1) * aucs.std(ddof=1) / np.sqrt(k)) if k > 1 else float("nan")
        res[f"h{H}"] = {
            "n_folds": k, "n_test_bars": int(n_tot), "n_eff": int(n_tot // H),
            "auc_mean": round(float(aucs.mean()), 4), "auc_ci95_half": round(half, 4),
            "folds_auc_above_half": int((aucs > 0.5).sum()),
            "acc_mean": round(float(np.mean([f["acc"] for f in folds])), 4),
            "always_up_acc": round(float(np.mean([max(f["up_share"], 1 - f["up_share"]) if False else f["up_share"] for f in folds])), 4),
            "up_share_range": [round(min(f["up_share"] for f in folds), 3), round(max(f["up_share"] for f in folds), 3)],
            "noise_band_per_fold_pp": round(100 * 1.96 * np.sqrt(0.25 / (np.mean([f["n"] for f in folds]) / H)), 1),
        }
        if H == 1:
            res["folds"] = folds
    out[name] = res
    h1, h4 = res["h1"], res["h4"]
    print(f"{name:>5}: bars {res['n_bars']:>7} | h1 AUC {h1['auc_mean']:.4f} ±{h1['auc_ci95_half']:.4f} ({h1['n_folds']} folds, "
          f"{h1['folds_auc_above_half']} > 0.5) acc {h1['acc_mean']:.3f} vs up {h1['always_up_acc']:.3f} | "
          f"h4 AUC {h4['auc_mean']:.4f} ±{h4['auc_ci95_half']:.4f}, n_eff {h4['n_eff']}")
json.dump(out, open(str(DATA_DIR / "timeframes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
