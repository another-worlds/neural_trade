"""Where (if anywhere) does the h1 dollar-delta std grow ~4x from the first to the last 10 % of a training block?
(a) loss_prune_v1 control cells' training blocks; (b) capacity_v1-style expanding blocks that start at
2022-11-22T12:18 and end at later dates (all ends <= 2025-07-20; data statistics only, no model)."""
import glob
import json
import os

import numpy as np
import pandas as pd

CSV = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
df = pd.read_csv(CSV, usecols=["timestamp", "close"])
ts = pd.to_datetime(df["timestamp"]).values
close = df["close"].to_numpy(np.float64)
del df
pos = pd.Series(np.arange(len(ts)), index=ts)


def stat(a, z, label):
    d = np.arange(a, z + 1)
    y = close[d + 15] - close[d]
    b = y / close[d] * 1e4
    k = len(d) // 10
    r_usd = y[-k:].std() / y[:k].std()
    r_bps = b[-k:].std() / b[:k].std()
    print(f"{label}: n {len(d)} {str(ts[a])[:16]}..{str(ts[z])[:16]}  last10/first10 std usd {r_usd:.2f}  bps {r_bps:.2f}"
          f"  (first10 ${y[:k].std():.1f}, last10 ${y[-k:].std():.1f})")


for cell in sorted(glob.glob("D:/Разобрать/nt/neural_trade/runs/scenarios/loss_prune_v1/*control__f-3*__s0")):
    B = json.load(open(os.path.join(cell, "meta.json")))["blocks"]
    a = int(pos[np.datetime64(B["train"]["first_timestamp"])])
    z = int(pos[np.datetime64(B["train"]["last_timestamp"])])
    stat(a, z, "loss_prune_v1 " + os.path.basename(cell)[-16:])

a0 = int(pos[np.datetime64("2022-11-22T12:18")])
for end in ("2023-01-12T12:45", "2023-03-15T00:00", "2023-06-30T00:00", "2023-12-31T00:00",
            "2024-06-30T00:00", "2024-12-31T00:00", "2025-07-20T00:00"):
    z = int(np.searchsorted(ts, np.datetime64(end))) - 1
    stat(a0, z, f"expanding to {end[:10]}")
