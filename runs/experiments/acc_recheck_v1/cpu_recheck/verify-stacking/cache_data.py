import numpy as np
import pandas as pd

SRC = "D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"
OUT = "D:/Разобрать/nt/acc_scratch/verify-stacking/long_ohlcv.npz"
df = pd.read_csv(SRC)
ts = pd.to_datetime(df["timestamp"]).values.astype("datetime64[m]").astype(np.int64)
np.savez(OUT, ts=ts, o=df["open"].values, h=df["high"].values, l=df["low"].values,
         c=df["close"].values, v=df["volume"].values)
d = np.diff(ts)
print("rows", len(df), "diff counts:", pd.Series(d).value_counts().head(8).to_dict())
