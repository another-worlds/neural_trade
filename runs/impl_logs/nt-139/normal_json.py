"""Write the variance figure's JSON for two normal frames (with and without windows/raw heads) to argv[1]."""
import json
import sys

import numpy as np

import neural_trade  # noqa: F401
from neural_trade.evaluation.frame import PredictionFrame
from neural_trade.visualization.analytics_variance import variance_analytics_figure

H = ("h0", "h1", "h2")
STEPS = (10, 15, 20)
rng = np.random.default_rng(7)
n, lookback = 3000, 60
total = n + lookback + max(STEPS)
vol = 20.0 * np.exp(0.5 * np.sin(np.arange(total) / 900.0) + 0.3 * rng.normal(size=total).cumsum() / 60)
close = 100_000 + np.cumsum(vol * rng.normal(size=total))
t = np.arange(lookback - 1, lookback - 1 + n)
y = np.column_stack([close[t + k] - close[t] for k in STEPS])
sigma = np.column_stack([vol[t] * np.sqrt(k) * np.exp(0.15 * rng.normal(size=n)) for k in STEPS])
delta = 0.02 * y + rng.normal(0, 5, (n, 3))
iv = {h: (delta[:, i] - 1.645 * sigma[:, i], delta[:, i] + 1.645 * sigma[:, i]) for i, h in enumerate(H)}
windows = np.stack([close[i - lookback + 1:i + 1] for i in t])


def fr(**kw):
    return PredictionFrame(
        y=y, last_close=np.full(n, 100_000.0), delta={h: delta[:, i] for i, h in enumerate(H)},
        direction_prob={h: np.full(n, 0.5) for h in H},
        variance_scaled={h: (sigma[:, i] / 100.0) ** 2 for i, h in enumerate(H)}, pred_scale=100.0,
        horizon_steps=STEPS, split="test", **kw)


raw = {h: delta[:, i] * 1.5 for i, h in enumerate(H)}
out = {
    "plain": variance_analytics_figure(fr(intervals=iv, X_raw=windows), None).to_plotly_json(),
    "raw": variance_analytics_figure(fr(intervals=iv, X_raw=windows), None, raw_delta=raw).to_plotly_json(),
    "noiv": variance_analytics_figure(fr(), None).to_plotly_json(),
    "cal": variance_analytics_figure(fr(intervals=iv), None).to_plotly_json(),
}
from plotly.utils import PlotlyJSONEncoder  # noqa: E402

with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(out, f, cls=PlotlyJSONEncoder, sort_keys=True)
print("written", sys.argv[1])
