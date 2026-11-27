"""Why does RSI period 9 (start weight 2e-6) show rel_rmse 0.085 at t=59 in period B? Error distribution."""
import numpy as np

import neural_trade  # noqa: F401
import tensorflow as tf  # noqa: F401
from neural_trade.indicators import Indicators
from neural_trade.indicators.base import compute_reference
import s2_real_data as S

df = S.load("2024-03-01", "2024-06-01", S.BURN_EWMA)
c = df["close"].to_numpy(np.float64)
scale = float(np.std(np.concatenate([c[h:] - c[:-h] for h in (10, 15, 20)])))
cl = c / scale
ends = S.windows(df, S.BURN_EWMA)
fam = Indicators.get("rsi")
for p in (9.0, 21.0):
    def sl(b):
        idx = ends[:, None] + np.arange(-(S.L + b) + 1, 1)[None, :]
        return cl[idx] - cl[ends][:, None]
    a = compute_reference(fam, sl(0), {"period": p})[0][:, -1]
    w = compute_reference(fam, sl(S.BURN_EWMA), {"period": p})[0][:, -1]
    e = np.abs(a - w)
    flat = np.array([np.sum(np.diff(sl(0)[i]) == 0) for i in range(len(ends))])
    big = e > 1.0
    print(f"rsi p={p}: median |err| {np.median(e):.2e} RSI pts, p99 {np.percentile(e, 99):.3f}, max {e.max():.2f}; "
          f"windows with |err|>1 pt: {big.sum()} of {len(e)}; their flat one-bar moves in window (median) "
          f"{np.median(flat[big]) if big.any() else float('nan')} vs all windows {np.median(flat)}")
    if big.any():
        i = np.argmax(e)
        print("   worst window end:", df.index[ends[i]], "in", a[i], "warm", w[i], "flat moves", flat[i])
