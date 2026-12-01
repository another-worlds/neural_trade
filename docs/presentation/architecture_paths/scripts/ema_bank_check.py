"""How well does a precomputed bank of EMAs on a log grid of periods reproduce an EMA with any period in between?
Hat (linear) interpolation in log-period between the two neighbouring bank periods. Binance BTC/USDT 1-minute (the
repo's 30-day file). Feature compared: the distance of the close to its EMA in units of its own RMS (what the network
reads). CPU, seconds."""
import sys
import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1], usecols=["close"])
x = df["close"].to_numpy(dtype=float)
n = len(x)


def ema(p):
    return pd.Series(x).ewm(alpha=2.0 / (p + 1.0), adjust=False).mean().to_numpy()


burn = 12000                       # evaluate after 12,000 bars, so periods up to ~2,000 are warm in both
rng = np.random.default_rng(0)
targets = np.exp(rng.uniform(np.log(5), np.log(2000), 60))   # 60 random periods, log-uniform in 5..2,000
print(f"{n} bars, evaluated on the last {n - burn}")
for ratio in (1.1, 1.2, 1.3, 1.5, 2.0):
    grid = 2.0 * ratio ** np.arange(0, int(np.ceil(np.log(4000 / 2.0) / np.log(ratio))) + 1)
    bank = {}
    rel, corr = [], []
    for p in targets:
        i = np.searchsorted(grid, p) - 1
        p1, p2 = grid[i], grid[i + 1]
        t = np.log(p / p1) / np.log(p2 / p1)
        for q in (p1, p2):
            if q not in bank:
                bank[q] = ema(q)
        approx = (1 - t) * bank[p1] + t * bank[p2]
        exact = ema(p)
        f_exact = (x - exact)[burn:]
        f_approx = (x - approx)[burn:]
        rel.append(np.sqrt(np.mean((f_approx - f_exact) ** 2)) / np.sqrt(np.mean(f_exact ** 2)))
        corr.append(np.corrcoef(f_exact, f_approx)[0, 1])
    rel, corr = np.array(rel), np.array(corr)
    print(f"ratio {ratio:>3}: {len(grid):>3} bank periods (2..4000) | feature error, % of its RMS: median {100 * np.median(rel):.2f}, "
          f"p95 {100 * np.percentile(rel, 95):.2f}, max {100 * rel.max():.2f} | corr min {corr.min():.5f}")
mem = n * 40 * 4 / 1e6
print(f"memory of a 40-period bank for one series on this file: {mem:.1f} MB; on 4.2M bars: {4.2e6 * 40 * 4 / 1e9:.2f} GB")
