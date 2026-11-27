"""Independent re-derivation: dollar vs bps std of the h-step deltas per block of the capacity_v1
control folds, from the raw CSV and the block timestamps in meta.json (no repo code used)."""
import glob
import json
import os

import numpy as np
import pandas as pd

CSV = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
CELLS = sorted(glob.glob("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/*control__f-9*__s0"))
OUT = "D:/Разобрать/nt/acc_scratch/verify-dollar-scale"
H = (10, 15, 20)
rng = np.random.default_rng(0)

df = pd.read_csv(CSV, usecols=["timestamp", "close"])
ts = pd.to_datetime(df["timestamp"]).values
close = df["close"].to_numpy(np.float64)
del df
pos = pd.Series(np.arange(len(ts)), index=ts)


def block_bars(b):
    a = int(pos[np.datetime64(b["first_timestamp"])])
    z = int(pos[np.datetime64(b["last_timestamp"])])
    d = np.arange(a, z + 1)
    assert len(d) == b["n"], (len(d), b["n"])
    # contiguity check (1-minute bars)
    dt = np.diff(ts[a:z + 1 + max(H)]).astype("timedelta64[s]").astype(int)
    return d, int((dt != 60).sum())


def deltas(d):
    y = np.stack([close[d + h] - close[d] for h in H], 1)
    bps = y / close[d][:, None] * 1e4
    return y, bps


def mbb_ratio(a, b, block=1440, nb=2000):
    """moving-block bootstrap CI of std(a)/std(b), a and b resampled independently (different blocks)."""
    def resample(x):
        n = len(x)
        k = int(np.ceil(n / block))
        starts = rng.integers(0, max(1, n - block + 1), size=(nb, k))
        idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(nb, -1)[:, :n]
        idx = np.minimum(idx, n - 1)
        return x[idx].std(axis=1)
    r = resample(a) / resample(b)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


rows = []
for cell in CELLS:
    m = json.load(open(os.path.join(cell, "meta.json")))
    B = m["blocks"]
    fold = B["fold"]
    blk = {}
    for name in ("train", "val", "cal", "test"):
        d, holes = block_bars(B[name])
        y, bps = deltas(d)
        blk[name] = dict(d=d, y=y, bps=bps, holes=holes, price=close[d])
    tr, te, ca = blk["train"], blk["test"], blk["cal"]
    pooled = tr["y"].reshape(-1).std()
    r = dict(fold=fold, holes={k: v["holes"] for k, v in blk.items()},
             n_train=len(tr["d"]),
             train_pooled_std_usd=pooled,
             train_h1_std_usd=tr["y"][:, 1].std(), cal_h1_std_usd=ca["y"][:, 1].std(),
             test_h1_std_usd=te["y"][:, 1].std(),
             train_h1_std_bps=tr["bps"][:, 1].std(), cal_h1_std_bps=ca["bps"][:, 1].std(),
             test_h1_std_bps=te["bps"][:, 1].std(),
             price_train_mean=tr["price"].mean(), price_test_mean=te["price"].mean(),
             price_cal_mean=ca["price"].mean())
    r["ratio_test_train_usd_h1"] = r["test_h1_std_usd"] / r["train_h1_std_usd"]
    r["ratio_test_trainpooled_usd_h1"] = r["test_h1_std_usd"] / pooled
    r["ratio_test_train_bps_h1"] = r["test_h1_std_bps"] / r["train_h1_std_bps"]
    r["ratio_cal_train_usd_h1"] = r["cal_h1_std_usd"] / r["train_h1_std_usd"]
    r["ratio_cal_train_bps_h1"] = r["cal_h1_std_bps"] / r["train_h1_std_bps"]
    r["ci_test_train_usd_h1"] = mbb_ratio(te["y"][:, 1], tr["y"][:, 1])
    r["ci_test_train_bps_h1"] = mbb_ratio(te["bps"][:, 1], tr["bps"][:, 1])
    # within train: first vs last 10 %
    n = len(tr["d"])
    k = n // 10
    f10, l10 = tr["y"][:k, 1], tr["y"][-k:, 1]
    fb, lb = tr["bps"][:k, 1], tr["bps"][-k:, 1]
    r["train_last10_over_first10_usd"] = l10.std() / f10.std()
    r["train_last10_over_first10_bps"] = lb.std() / fb.std()
    r["ci_train_l10_f10_usd"] = mbb_ratio(l10, f10, block=min(1440, k // 3))
    # deciles of the training block's h1 dollar std
    r["train_decile_std_usd"] = [float(tr["y"][i * k:(i + 1) * k, 1].std()) for i in range(10)]
    # the scaler stored with the run
    try:
        import joblib
        s = joblib.load(os.path.join(cell, "scaler.joblib"))
        r["stored_scaler_scale"] = float(s.scale_[0])
        r["stored_scaler_mean"] = float(s.mean_[0])
    except Exception as e:  # noqa
        r["stored_scaler_scale"] = str(e)
    # stored test y equals mine?
    z = np.load(os.path.join(cell, "predictions_oos.npz"))
    r["stored_test_y_matches"] = bool(np.allclose(z["y"], te["y"]))
    r["stored_test_anchor_matches"] = bool(np.array_equal(z["extra__anchor_bar"], te["d"]))
    rows.append(r)

for r in rows:
    print(f"fold {r['fold']}: n_train {r['n_train']} holes {r['holes']}")
    print(f"  train pooled std ${r['train_pooled_std_usd']:.2f} (stored scaler {r['stored_scaler_scale']}), "
          f"train h1 ${r['train_h1_std_usd']:.2f}, cal h1 ${r['cal_h1_std_usd']:.2f}, test h1 ${r['test_h1_std_usd']:.2f}")
    print(f"  test/train h1 usd {r['ratio_test_train_usd_h1']:.2f} CI {np.round(r['ci_test_train_usd_h1'], 2)}  "
          f"test/train-pooled {r['ratio_test_trainpooled_usd_h1']:.2f}  "
          f"bps {r['ratio_test_train_bps_h1']:.2f} CI {np.round(r['ci_test_train_bps_h1'], 2)}")
    print(f"  cal/train h1 usd {r['ratio_cal_train_usd_h1']:.2f} bps {r['ratio_cal_train_bps_h1']:.2f}; "
          f"price train {r['price_train_mean']:.0f} cal {r['price_cal_mean']:.0f} test {r['price_test_mean']:.0f}")
    print(f"  train last10/first10 usd {r['train_last10_over_first10_usd']:.2f} CI "
          f"{np.round(r['ci_train_l10_f10_usd'], 2)} bps {r['train_last10_over_first10_bps']:.2f}")
    print(f"  train decile std usd {np.round(r['train_decile_std_usd'], 1)}")
    print(f"  stored y match {r['stored_test_y_matches']} anchors {r['stored_test_anchor_matches']}")

json.dump(rows, open(os.path.join(OUT, "s1_scale_ratios.json"), "w"), indent=1, default=float)
