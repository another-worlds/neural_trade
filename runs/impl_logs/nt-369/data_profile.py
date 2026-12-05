"""NT-369: how often the bundled 30-day file (the golden and CI data) and the reference windows carry the flat patterns
the ratio channels divide by: exact zero one-bar close moves, zero-range bars (high == low), zero true range, zero
volume, and the first-move statistics of each model window (where the EWMA states start at 0).

Usage: python data_profile.py <out.json>
"""
import json
import sys

import numpy as np
import pandas as pd

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.data.processor import split_arrays
from neural_trade.data.scaling import fit_target_scaler

out = {}
df = pd.read_csv("binance_btcusdt_1min_ccxt.csv")
cols = {c.lower(): c for c in df.columns}
o, h, lo, c, v = (df[cols[k]].to_numpy(np.float64) for k in ("open", "high", "low", "close", "volume"))
dc = np.diff(c)
out["file_rows"] = int(len(df))
out["share_zero_close_move"] = float((dc == 0).mean())
out["share_zero_range_bars"] = float((h == lo).mean())
out["share_flat_bars_ohlc_equal_prev_close"] = float(((h[1:] == lo[1:]) & (h[1:] == c[:-1])).mean())
out["share_zero_volume"] = float((v == 0).mean())
out["min_positive_volume"] = float(v[v > 0].min())
out["share_volume_below_1e-4_mean"] = float((v < 1e-4 * v.mean()).mean())
nz = np.abs(dc[dc != 0])
out["smallest_nonzero_close_move_usd"] = float(nz.min())
out["close_move_abs_quantiles_usd"] = {q: float(np.quantile(np.abs(dc), q)) for q in (0.01, 0.05, 0.1, 0.5)}
# the longest run of exactly equal closes
run = best = 0
for z in (dc == 0):
    run = run + 1 if z else 0
    best = max(best, run)
out["longest_equal_close_run_bars"] = int(best)

cfg = Config()
B = split_arrays(cfg)
ts = fit_target_scaler(B["train"]["y"])
scale = float(ts.scale_[0])
out["target_scale_usd"] = scale
out["tick_in_input_units"] = 0.01 / scale
lvl = float(np.median(c))
ulp = float(np.spacing(np.float32(lvl)))
out["float32_ulp_of_median_price_usd"] = ulp
out["float32_ulp_in_input_units"] = ulp / scale
series = list(cfg.INPUT_SERIES)
for blk in ("train", "val", "cal", "test"):
    Xm, lc = B[blk]["X_model"], B[blk]["last_close"]
    ci, hi_, lo_ = series.index("close"), series.index("high"), series.index("low")
    close_n = (Xm[..., ci] - lc[:, None]) / scale
    high_n = (Xm[..., hi_] - lc[:, None]) / scale
    low_n = (Xm[..., lo_] - lc[:, None]) / scale
    d1 = np.abs(close_n[:, 1] - close_n[:, 0])
    tp = (high_n + low_n + close_n) / 3.0
    dtp1 = np.abs(tp[:, 1] - tp[:, 0])
    out[blk] = {"n_windows": int(len(Xm)),
                "first_close_move_zero": int((d1 == 0).sum()),
                "first_close_move_below": {str(t): int((d1 < t).sum()) for t in (1e-5, 1e-4, 1e-3, 1e-2)},
                "first_tp_move_below": {str(t): int((dtp1 < t).sum()) for t in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)},
                "bar0_zero_range": int((high_n[:, 0] == low_n[:, 0]).sum())}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
