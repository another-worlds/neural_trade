"""The base-rate trap on daily BTC bars (long file, bars up to 2025-07-20): the share of 'up' outcomes at horizons 1/5/15
days in rolling ~200-day windows, and the noise band of an accuracy measured on such a test. CPU, seconds."""
from pathlib import Path as _Path
_HERE = _Path(__file__).resolve().parent
REPO_ROOT = _HERE.parents[3]          # docs/presentation/strategy_vision/scripts -> repo root
DATA_DIR = _HERE.parent / "data"     # outputs live next to the page builder
import json, sys, io
import numpy as np, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
df = pd.read_csv(str(REPO_ROOT / "Bitcoin_BTCUSDT.csv"), usecols=["timestamp", "close"], parse_dates=["timestamp"])
df = df[df["timestamp"] <= "2025-07-20"].set_index("timestamp")
d = df["close"].resample("1D").last().dropna()
out = {"n_days": int(len(d)), "start": str(d.index[0].date()), "end": str(d.index[-1].date()), "windows": {}}
W = 200
for h in (1, 5, 15):
    up = (d.shift(-h) > d).astype(float)[:-h]
    roll = up.rolling(W).mean().dropna()
    out["windows"][h] = {
        "overall_up_share": round(float(up.mean()), 4),
        "rolling_up_share_p5_p50_p95": [round(float(x), 3) for x in np.percentile(roll, [5, 50, 95])],
        "share_of_windows_with_up_share_ge_0.60": round(float((roll >= 0.60).mean()), 3),
        "max_rolling_up_share": round(float(roll.max()), 3),
        "n_eff_in_200_day_test": W // h,
        "accuracy_95_halfwidth_pp": round(100 * 1.96 * np.sqrt(0.25 / (W // h)), 1),
        # monthly series for a chart: rolling up-share sampled every 30 days
        "series": [[str(i.date()), round(float(v), 3)] for i, v in roll.iloc[::30].items()],
    }
json.dump(out, open(str(DATA_DIR / "daily_baserate.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for h, v in out["windows"].items():
    print(h, {k: v[k] for k in v if k != "series"})
print(out["n_days"], out["start"], out["end"])
