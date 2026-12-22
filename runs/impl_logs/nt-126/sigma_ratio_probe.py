"""How low does a 60-bar window's realised sigma go, relative to the typical sigma, on the bundled CSV?

numpy only (no TensorFlow). typical_h = pooled sd of the raw h-bar deltas over h in {10, 15, 20} (the target scaler's
scale) / last close * sqrt(h / mean h); realised_h = std of the 59 one-bar returns * sqrt(h)."""
import sys

import numpy as np
import pandas as pd

csv = sys.argv[1]
df = pd.read_csv(csv)
col = [c for c in df.columns if c.lower() == "close"][0]
close = df[col].to_numpy(dtype=np.float64)
L, H = 60, np.array([10, 15, 20])
n = len(close) - L - H.max()
idx = np.arange(L, L + n)
win = np.lib.stride_tricks.sliding_window_view(close, L)[:n]          # window i: close[i:i+L], last = close[i+L-1]
last = win[:, -1]
deltas = np.stack([close[idx - 1 + h] - last for h in H], axis=1)
pooled_sd = deltas.reshape(-1).std()
ret = np.diff(win, axis=1) / win[:, :-1]
step_sd = ret.std(axis=1)
print(f"windows {n}, pooled sd of deltas {pooled_sd:.3f} quote units, median last close {np.median(last):.1f}")
for j, h in enumerate(H):
    typ = pooled_sd / last * np.sqrt(h / H.mean())
    real = step_sd * np.sqrt(h)
    ratio = real / typ
    q = np.quantile(ratio, [0.0, 1e-4, 1e-3, 0.01, 0.05, 0.5, 0.95, 0.99])
    print(f"h={h}: realised/typical quantiles 0, 1e-4, 1e-3, 0.01, 0.05, 0.5, 0.95, 0.99 = "
          + ", ".join(f"{v:.3f}" for v in q)
          + f"; flat windows (step sd exactly 0): {int(np.sum(step_sd == 0))}; below 0.1: {int(np.sum(ratio < 0.1))}"
          + f"; below 0.25: {int(np.sum(ratio < 0.25))}")
