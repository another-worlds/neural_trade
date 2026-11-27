"""Step 2: how far the in-window (restarted) indicator is from the warmed-up one, on real BTC bars.

For non-overlapping 60-bar windows (ends spaced SPACING bars apart) of the long file, every
default family instance is computed twice with the project's own family code
(neural_trade.indicators.base.compute_reference, the scan EWMA):
  * in-window: on the 60 bars only (what the model computes; the matrix EWMA equals the scan
    to float32 round-off, step 1);
  * warm: on BURN extra bars before the window plus the window, last 60 positions kept.
OHLC are divided by a target-like scale (std of the pooled 10/15/20-bar close deltas of the
period) and volume by its period mean, as the window-relative normaliser does (the soft sign
gates of OBV / MFI / ADX are not scale-invariant). Price-drawn channels are compared as
(channel - close[t]); the others as they are.

Metrics per channel and window position t: rel_rmse = RMS(in - warm) / SD(warm signal) and
corr(in, warm). Windows are SPACING bars apart, so the start-state errors are nearly
independent between windows; a bootstrap over windows gives the 95% CI of rel_rmse at t = 59.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

import neural_trade  # noqa: F401
import tensorflow as tf  # noqa: F401
from neural_trade.indicators import Indicators
from neural_trade.indicators.base import compute_reference

CSV = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
OUT = sys.argv[1] if len(sys.argv) > 1 else "s2_real_data.json"
L = 60
SPACING = 120
BURN_EWMA = 1500
BURN_SOFT = 200
PERIODS = {
    "A_2022-12_2023-03": ("2022-12-02", "2023-03-05"),
    "B_2024-03_2024-06": ("2024-03-01", "2024-06-01"),
}

DEFAULTS = {
    "ma": [5, 10, 30],
    "macd": [{"fast": 12, "slow": 26, "signal": 9}, {"fast": 5, "slow": 35, "signal": 5},
             {"fast": 8, "slow": 17, "signal": 9}],
    "rsi": [9, 14, 21],
    "bb": [10, 20, 25],
    "atr": [7, 14, 28],
    "stoch": [{"k_period": 14, "d_period": 3}, {"k_period": 9, "d_period": 3},
              {"k_period": 21, "d_period": 5}],
    "willr": [7, 14, 28],
    "keltner": [{"period": 20, "atr_period": 10}, {"period": 10, "atr_period": 10},
                {"period": 40, "atr_period": 20}],
    "obv": [10, 20, 40],
    "vwap": [10, 20, 40],
    "mfi": [7, 14, 28],
    "adx": [7, 14, 28],
    "cci": [10, 20, 40],
    "donchian": [10, 20, 55],
}
# medians over the 5 capacity_v1 control cells of the p50 APPLIED period (eval_report_dev.json),
# for the long instances: what the trained default network actually applied
APPLIED = {
    "ma": [35.1],          # placeholder overwritten below from the reports
}
SOFT = {"stoch", "willr", "donchian"}


def load(start, stop, burn):
    df = pd.read_csv(CSV, parse_dates=["timestamp"])
    df = df.set_index("timestamp")
    t0 = pd.Timestamp(start) - pd.Timedelta(minutes=burn + 10)
    df = df.loc[t0:pd.Timestamp(stop)]
    return df


def windows(df, burn):
    n = len(df)
    ends = np.arange(burn + L - 1 + 10, n, SPACING)
    return ends


def channels_of(family, close, ser, periods):
    return compute_reference(family, close, periods, series=ser)


def analyse(df, fam_insts, label):
    c = df["close"].to_numpy(np.float64)
    deltas = np.concatenate([c[h:] - c[:-h] for h in (10, 15, 20)])
    scale = float(np.std(deltas))
    vmean = float(df["volume"].mean())
    o = df["open"].to_numpy(np.float64) / scale
    hi = df["high"].to_numpy(np.float64) / scale
    lo = df["low"].to_numpy(np.float64) / scale
    cl = c / scale
    vo = df["volume"].to_numpy(np.float64) / vmean
    ends = windows(df, BURN_EWMA)
    print(f"[{label}] bars {len(df)} windows {len(ends)} target-like scale {scale:.2f} $")
    res = {"scale": scale, "n_windows": int(len(ends)), "families": {}}
    rng = np.random.default_rng(0)
    for fam_name, insts in fam_insts.items():
        family = Indicators.get(fam_name)
        burn = BURN_SOFT if fam_name in SOFT else BURN_EWMA
        for i, inst in enumerate(insts):
            periods = family.parse_instance(inst)
            def sl(arr, b):
                idx = ends[:, None] + np.arange(-(L + b) + 1, 1)[None, :]
                return arr[idx]
            # shift by the window's last close (window-relative), same shift for the warm slice
            last = cl[ends][:, None]
            def build(b):
                ser = {"open": sl(o, b) - last, "high": sl(hi, b) - last, "low": sl(lo, b) - last,
                       "volume": sl(vo, b)}
                return sl(cl, b) - last, ser
            cw, sw = build(0)
            cb, sb = build(burn)
            chunk = 200 if fam_name in SOFT else len(ends)
            inw, warm = [], []
            for s in range(0, len(ends), chunk):
                e = slice(s, s + chunk)
                a = channels_of(family, cw[e], {k: v[e] for k, v in sw.items()}, periods)
                b = channels_of(family, cb[e], {k: v[e] for k, v in sb.items()}, periods)
                inw.append(a)
                warm.append([x[:, -L:] for x in b])
            nch = len(inw[0])
            key = f"{fam_name}[{i}] {json.dumps(periods)}"
            res["families"][key] = {}
            for ch in range(nch):
                A = np.concatenate([blk[ch] for blk in inw]).astype(np.float64)
                W = np.concatenate([blk[ch] for blk in warm]).astype(np.float64)
                spec = family.channels[ch]
                if spec.draw == "price":
                    sig = W - cw
                else:
                    sig = W
                err = A - W
                sd = sig.std(axis=0)
                rel = np.sqrt((err ** 2).mean(axis=0)) / np.where(sd > 0, sd, np.nan)
                corr = np.array([np.corrcoef(A[:, t] - (cw[:, t] if spec.draw == "price" else 0),
                                             sig[:, t])[0, 1] if sd[t] > 0 else np.nan
                                 for t in range(L)])
                # bootstrap CI of rel_rmse at t = 59
                e59, s59 = err[:, -1], sig[:, -1]
                bs = []
                for _ in range(400):
                    j = rng.integers(0, len(e59), len(e59))
                    bs.append(np.sqrt((e59[j] ** 2).mean()) / s59[j].std())
                first_ok = int(np.argmax(rel < 0.1)) if np.any(rel < 0.1) else -1
                res["families"][key][spec.name] = {
                    "rel_rmse_t59": float(rel[-1]), "rel_rmse_t59_ci95": [float(np.percentile(bs, 2.5)),
                                                                        float(np.percentile(bs, 97.5))],
                    "corr_t59": float(corr[-1]),
                    "rel_rmse_t29": float(rel[29]), "rel_rmse_t9": float(rel[9]),
                    "rel_rmse_mean_over_t": float(np.nanmean(rel)),
                    "n_pos_rel_lt_0.1": int(np.sum(rel < 0.1)),
                    "first_t_rel_lt_0.1": first_ok,
                }
                r = res["families"][key][spec.name]
                print(f"  {key[:60]:60s} {spec.name:12s} t59 rel {r['rel_rmse_t59']:.3f} "
                      f"[{r['rel_rmse_t59_ci95'][0]:.3f},{r['rel_rmse_t59_ci95'][1]:.3f}] corr {r['corr_t59']:.4f} "
                      f"t29 {r['rel_rmse_t29']:.3f} t9 {r['rel_rmse_t9']:.3f} pos<0.1 {r['n_pos_rel_lt_0.1']}/60")
    return res


def main():
    fam_sets = {"default": DEFAULTS}
    if len(sys.argv) > 2:
        fam_sets["applied_p50"] = json.load(open(sys.argv[2]))
    out = {}
    for label, (a, b) in PERIODS.items():
        t = time.time()
        df = load(a, b, BURN_EWMA)
        for setname, fam in fam_sets.items():
            out[f"{label}|{setname}"] = analyse(df, fam, f"{label}|{setname}")
        print(f"[{label}] {time.time() - t:.0f} s")
        json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
