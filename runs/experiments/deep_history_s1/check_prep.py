"""Checks of prep.py on the Binance file: labels, rolling windows, indicators against seriesnet's own, no look-ahead."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "seriesnet_s1"))
from bank import build, grid
from seriesnet import DIR_CH, DirNet, Rows, VarNet
import prep
D = prep.OUT / "binance"
L = lambda k: np.load(D / f"{k}.npy", mmap_mode="r")
df = pd.read_csv(prep.SRC["binance"][0])
c, h, lo, v = (df[k].to_numpy(float) for k in ("close", "high", "low", "volume"))
r = np.diff(np.log(c), prepend=np.log(c[0]))
rng = np.random.default_rng(0)
ok = L("ok"); a = rng.choice(np.flatnonzero(ok), 400)
bad = 0
for t in a[:200]:
    for j, k in enumerate(prep.H):
        bad += abs(L("fut")[t, j] - (c[t + k] / c[t] - 1)) > 2e-7
        bad += abs(L("futrv")[t, j] - np.sum(r[t + 1:t + k + 1] ** 2)) > 1e-3 * np.sum(r[t + 1:t + k + 1] ** 2) + 1e-12
    for s in (1, 5, 30):
        w = slice(t - s + 1, t + 1); x = L(f"s{s}")[t]; hh, ll = h[w].max(), lo[w].min()
        want = [np.log(c[t] / c[t - s]), np.sum(r[w] ** 2), np.log(hh / ll), ((c[t] - ll) / (hh - ll) if hh > ll else .5) - .5, v[w].sum(), np.sum(np.sign(r[w]) * v[w])]
        bad += int(np.sum(np.abs(x - want) > 1e-3 * np.abs(want) + 1e-6))
print("mismatches of labels and windows in 200 random minutes:", bad)
B = build(df.iloc[:200000], grid())
a = a[a < 200000]
net = DirNet(3, 0, False); raw = net.raw(Rows(B, a, grid(), DIR_CH)); mine = L("ind")[a]
print("indicators against seriesnet (correlation per column, lowest):", round(min(np.corrcoef(raw[:, j], mine[:, j])[0, 1] for j in range(raw.shape[1])), 5), "| columns", mine.shape[1], net.names())
vn = VarNet(3, False); rv = vn.raw(Rows(B, a, grid(), VarNet.channels)); print("log variances: lowest correlation", round(min(np.corrcoef(rv[:, j], L("lvar")[a][:, j])[0, 1] for j in range(rv.shape[1])), 5))
for k in ("s1", "s5", "s30", "ref", "ind", "lvar", "clock", "fut", "futrv"):
    x = np.asarray(L(k)[ok][::50]); print(f"{k:6s} finite {np.isfinite(x).all()}  std by column", np.array2string(x.std(0), precision=3, suppress_small=False, max_line_width=250))
B = prep.OUT / "bitstamp"; okb = np.load(B / "ok.npy")
for k in ("s1", "s30", "ref", "ind", "lvar", "fut", "futrv"):
    x = np.asarray(np.load(B / f"{k}.npy", mmap_mode="r")[np.flatnonzero(okb)[::400]]); print(f"bitstamp {k:6s} finite {np.isfinite(x).all()} max |x| {np.abs(x).max():.3g}")
