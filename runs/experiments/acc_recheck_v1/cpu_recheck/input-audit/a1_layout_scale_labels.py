"""input-audit A1: capacity_v1 layout, target/input scale, deadband masks, and fitting-free rank checks.

No model is trained. Uses the package's own DataProcessor + make_plan to get the exact anchors and folds
of configs/scenarios/capacity_v1.yaml (CSV_PATH re-pointed to the moved repo). Only folds whose test block
ends before 2025-07-20 are read for statistics.
Output: out_a1.json next to this script.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import neural_trade  # noqa: F401  (before tensorflow, per CLAUDE.md)
from neural_trade.core.config import Config
from neural_trade.data.processor import DataProcessor
from neural_trade.data.plan import make_plan

REPO = Path("D:/Разобрать/nt/neural_trade")
OUT = Path(__file__).with_name("out_a1.json")
PROTECT = pd.Timestamp("2025-07-20")
H = [10, 15, 20]
rng = np.random.default_rng(0)

cfg = Config.from_yaml(REPO / "configs/default.yaml").override(
    CSV_PATH=str(REPO / "Bitcoin_BTCUSDT.csv"), N_FOLDS=100, MAX_SEQUENCE_COUNT=1500000,
    VAL_FRACTION=0.02, CAL_FRACTION=0.02, SHUFFLE_BUFFER=0, BATCH_SIZE=1024, EPOCHS=14)
dp = DataProcessor(cfg)
df, close = dp.load_and_prepare_data()
plan = make_plan(cfg, df)
ts = pd.to_datetime(df["timestamp"]).dt.tz_localize(None).to_numpy() if getattr(df["timestamp"].dtype, "tz", None) else pd.to_datetime(df["timestamp"]).to_numpy()
anchors = plan.anchors.astype(np.int64)
close = close.astype(np.float64)
lc = close[anchors - 1]
Y = np.stack([close[anchors + h - 1] - lc for h in H], axis=1)       # dollar deltas, as windowing.py:135
R = Y / lc[:, None]                                                   # returns (labels use y/last_close)
anchor_time = ts[anchors - 1]
print("anchors", len(anchors), "first", anchor_time[0], "last", anchor_time[-1], "folds", len(plan.folds), flush=True)


def win_stats(idx):
    """sigma of 1-bar close changes over the 60-bar window, trailing 15-bar return, 60-bar range position."""
    a = anchors[idx]
    offs = np.arange(-60, 0)
    W = close[a[:, None] + offs[None, :]]
    d = np.diff(W, axis=1)
    sig = d.std(axis=1)
    r15 = W[:, -1] - close[a - 1 - 15]
    pos = (W[:, -1] - W.min(axis=1)) / (W.max(axis=1) - W.min(axis=1) + 1e-9)
    return sig, r15, pos


def auc(score, label):
    r = rankdata(score)
    npos = label.sum()
    nneg = len(label) - npos
    return (r[label == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def block_boot_auc(score, label, block=60, reps=200):
    n = len(score)
    nb = int(np.ceil(n / block))
    out = []
    for _ in range(reps):
        starts = rng.integers(0, n - block, nb)
        ii = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out.append(auc(score[ii], label[ii]))
    return float(np.std(out))


res = {"n_anchors": int(len(anchors)), "first_anchor": str(anchor_time[0]), "last_anchor": str(anchor_time[-1]),
       "n_usable_folds": len(plan.folds), "folds": {}}
fold_ids = [-96, -95, -94, -93, -92]
for fi in fold_ids:
    f = plan.fold(fi)
    if anchor_time[f.test[-1]] >= PROTECT:
        continue
    d = {}
    for name in ("train", "val", "cal", "test"):
        idx = getattr(f, name)
        d[f"n_{name}"] = int(len(idx))
        d[f"{name}_span"] = [str(anchor_time[idx[0]])[:16], str(anchor_time[idx[-1]])[:16]]
    tr, te = f.train, f.test
    d["neff_h1_train"] = int(len(tr) // 15)
    d["neff_h1_test"] = int(len(te) // 15)
    # target scaler (processor.py:275 / trainer.py:326): pooled mean/std of train deltas
    ytr = Y[tr]
    d["target_mean_usd"] = float(ytr.mean()); d["target_std_usd"] = float(ytr.std())
    d["drift_over_std"] = float(ytr.mean() / ytr.std())
    d["test_over_train_std_h1_usd"] = float(Y[te, 1].std() / Y[tr, 1].std())
    d["test_over_train_std_h1_bps"] = float(R[te, 1].std() / R[tr, 1].std())
    d["price_level_train_first_last"] = [float(lc[tr[0]]), float(lc[tr[-1]])]
    # deadband 5 bps mask share (losses/functions.py:686-690, DIR_DEADBAND_BPS)
    d["masked_share_5bps_train"] = [float((np.abs(R[tr, k]) <= 5e-4).mean()) for k in range(3)]
    d["masked_share_5bps_test"] = [float((np.abs(R[te, k]) <= 5e-4).mean()) for k in range(3)]
    # fitting-free rank checks on test (sign of each score fixed on the TRAIN block)
    sig_tr, r15_tr, pos_tr = win_stats(tr)
    sig_te, r15_te, pos_te = win_stats(te)
    feats_tr = {"r15_usd": r15_tr, "r15_over_sigma": r15_tr / (sig_tr + 1e-9), "range_pos": pos_tr}
    feats_te = {"r15_usd": r15_te, "r15_over_sigma": r15_te / (sig_te + 1e-9), "range_pos": pos_te}
    d["rank_auc_test"] = {}
    for k, h in enumerate(H):
        mtr = np.abs(R[tr, k]) > 5e-4
        mte = np.abs(R[te, k]) > 5e-4
        ltr = (R[tr, k] > 0).astype(int)
        lte = (R[te, k] > 0).astype(int)
        for fname in feats_te:
            s = 1.0 if auc(feats_tr[fname][mtr], ltr[mtr]) >= 0.5 else -1.0
            a = auc(s * feats_te[fname][mte], lte[mte])
            se = block_boot_auc(s * feats_te[fname][mte], lte[mte])
            d["rank_auc_test"][f"h{k}_{fname}"] = [round(float(a), 4), round(se, 4), int(s)]
    res["folds"][str(fi)] = d
    print(fi, json.dumps(d)[:400], flush=True)

# paired differences over folds: r15_over_sigma minus r15_usd
for k in range(3):
    diffs = [res["folds"][str(fi)]["rank_auc_test"][f"h{k}_r15_over_sigma"][0]
             - res["folds"][str(fi)]["rank_auc_test"][f"h{k}_r15_usd"][0] for fi in fold_ids if str(fi) in res["folds"]]
    m = float(np.mean(diffs)); s = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else float("nan")
    res[f"paired_h{k}_sigma_minus_usd"] = {"diffs": diffs, "mean": m, "t": m / (s / np.sqrt(len(diffs)))}

# all usable folds with test end before PROTECT: scale mismatch the window_relative normaliser sees
ratios_usd, ratios_bps, within_train = [], [], []
for f in plan.folds:
    if anchor_time[f.test[-1]] >= PROTECT:
        continue
    tr, te = f.train, f.test
    ratios_usd.append(float(Y[te, 1].std() / Y[tr, 1].std()))
    ratios_bps.append(float(R[te, 1].std() / R[tr, 1].std()))
    # within the expanding training block: std of the h1 dollar delta, last 10% vs first 10%
    n10 = max(1, len(tr) // 10)
    within_train.append(float(Y[tr[-n10:], 1].std() / Y[tr[:n10], 1].std()))
ru, rb = np.array(ratios_usd), np.array(ratios_bps)
res["all_folds_pre_protect"] = {
    "n": int(len(ru)),
    "test_over_train_std_usd_pctl_5_50_95": np.percentile(ru, [5, 50, 95]).round(3).tolist(),
    "test_over_train_std_bps_pctl_5_50_95": np.percentile(rb, [5, 50, 95]).round(3).tolist(),
    "share_outside_0.67_1.5_usd": float(((ru < 0.67) | (ru > 1.5)).mean()),
    "within_train_last10_over_first10_usd_pctl_5_50_95": np.percentile(within_train, [5, 50, 95]).round(3).tolist(),
}

# whole history up to PROTECT: yearly std of 15-min change in USD and bps (why dollars are not scale-free)
yr = pd.Series(anchor_time).dt.year.to_numpy()
full = pd.read_csv(REPO / "Bitcoin_BTCUSDT.csv", usecols=["timestamp", "close"])
t = pd.to_datetime(full["timestamp"], unit="s" if np.issubdtype(full["timestamp"].dtype, np.number) else None)
full = full.assign(t=t).set_index("t")
full = full[full.index < PROTECT]
c = full["close"].to_numpy(np.float64)
d15 = c[15:] - c[:-15]
r15 = d15 / c[:-15]
years = full.index[:-15].year
res["yearly_15min"] = {}
for y in sorted(set(years)):
    m = years == y
    res["yearly_15min"][int(y)] = {"price_median": float(np.median(c[:-15][m])), "std_usd": float(d15[m].std()),
                                   "std_bps": float(r15[m].std() * 1e4),
                                   "masked_share_5bps": float((np.abs(r15[m]) <= 5e-4).mean())}

# EWMA warm-up inside a 60-bar window (utils/math.py:187-189: ema[0] = x[0])
res["ewma_weight_on_first_bar_at_last_step"] = {p: float((1 - 2 / (p + 1)) ** 59) for p in (5, 10, 14, 20, 28, 30, 40, 55, 60, 75)}
res["ewma_first_step_where_x0_weight_below_5pct"] = {p: int(np.ceil(np.log(0.05) / np.log(1 - 2 / (p + 1))))
                                                     for p in (5, 10, 14, 20, 28, 30, 40, 55, 60, 75)}
OUT.write_text(json.dumps(res, indent=1, default=str))
print("wrote", OUT)
