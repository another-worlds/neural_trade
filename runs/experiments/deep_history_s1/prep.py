"""deep_history_s1: per-minute features of a market file, for a network whose data lives on the GPU.

Everything at row t is a function of bars up to t; labels are separate. Raw rolling sums are stored, the network divides
them by the anchor's own scales (sigma_ref, vol_ref), so its input has no price or volume units.

Files (npy, float32) in D:/Разобрать/nt/nt_hyp_data/deep/<name>/:
  s1, s5, s30   [n, 6]  over the last s bars: return, realised variance, log range, close position in the range, volume, signed volume
  ref           [n, 2]  sigma_ref = sqrt(EMA_1440(r^2)), vol_ref = EMA_1440(volume)
  ind           [n, 19] the linear network's indicators at textbook periods (seriesnet_s1.DIR_INIT)
  lvar          [n, 11] ln EMA(r^2) at 4, 15, 60, 240, 1440; ln EMA(Parkinson) at 4, 15, 60, 240; ln EMA(volume) at 15, 240
  clock         [n, 7]  hour harmonics and weekend (UTC)
  fut           [n, 5]  close[t+h] / close[t] - 1 for h = 10, 15, 20, 60, 240
  futrv         [n, 5]  the sum of squared log returns of the next h bars
  ok            [n]     1 when the last 60 bars and the next 240 are real (at most 2 missing minutes) and a day of history exists
  minute        [n]     minutes since 1970, UTC;  close [n] float64
Run: python prep.py bitstamp|binance|<planted name>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("D:/Разобрать/nt")
OUT = ROOT / "nt_hyp_data/deep"
sys.path.insert(0, str(ROOT / "nt_tactical/runs/tactical/common"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "seriesnet_s1"))
H = (10, 15, 20, 60, 240)
SRC = {"bitstamp": (ROOT / "nt_recut_data/Bitcoin_BTCUSDT_cut.csv", "bitstamp"),
       "binance": (ROOT / "nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv", "binance")}
for k in ("X20", "X35", "R10", "N0"):
    SRC[k] = (ROOT / f"nt_hyp_data/planted/{k}.csv", "binance")


def load(name):
    from timefix import to_utc
    path, clock = SRC[name]
    d = pd.read_csv(path, usecols=["timestamp", "open", "high", "low", "close", "volume"])
    t = to_utc(pd.to_datetime(d["timestamp"]), clock)
    m = (t.to_numpy().astype("datetime64[m]")).astype(np.int64)
    d["m"] = m
    d = d.drop_duplicates("m").sort_values("m")
    m0, m1 = int(d["m"].iloc[0]), int(d["m"].iloc[-1])
    full = pd.DataFrame({"m": np.arange(m0, m1 + 1)}).merge(d.drop(columns="timestamp"), on="m", how="left")
    miss = full["close"].isna().to_numpy()
    c = full["close"].ffill()
    for k in ("open", "high", "low", "close"):
        full[k] = full[k].where(~miss, c)
    full["volume"] = full["volume"].fillna(0.0)
    if name == "bitstamp":
        assert pd.Timestamp(m1 * 60, unit="s") <= pd.Timestamp("2025-07-21 05:00")
    return full, miss


def roll_sum(x, s):
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.empty(len(x))
    out[s - 1:] = c[s:] - c[:-s]
    out[:s - 1] = c[1:s]
    return out


def fut_sum(x, h):
    """sum of x[t+1 .. t+h]; NaN where the future is not there."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[:len(x) - h] = c[h + 1:] - c[1:len(x) - h + 1]
    return out


def main(name):
    from bank import ema
    from seriesnet import DIR_INIT, VAR_INIT
    df, miss = load(name)
    o, h, lo, c, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    n = len(c)
    lc = np.log(c)
    r = np.diff(lc, prepend=lc[0])
    r2, sgv = r * r, np.sign(r) * v
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    save = lambda k, a: np.save(d / f"{k}.npy", np.asarray(a, np.float32))  # noqa: E731
    hs, ls = pd.Series(h), pd.Series(lo)
    for s in (1, 5, 30):
        hh = hs.rolling(s, min_periods=1).max().to_numpy()
        ll = ls.rolling(s, min_periods=1).min().to_numpy()
        back = np.concatenate([np.full(s, lc[0]), lc[:-s]])
        save(f"s{s}", np.column_stack([lc - back, roll_sum(r2, s), np.log(hh / ll),
                                       np.where(hh > ll, (c - ll) / np.where(hh > ll, hh - ll, 1), .5) - .5,
                                       roll_sum(v, s), roll_sum(sgv, s)]))
    save("ref", np.column_stack([np.sqrt(ema(r2, 1440) + 1e-10), ema(v, 1440) + 1e-6]))
    rng = np.log(h / lo) ** 2 / (4 * np.log(2.0))
    ref = lc - lc[0]
    E = {}

    def em(key, x, p):
        if (key, p) not in E:
            E[key, p] = ema(x, p)
        return E[key, p]

    up, dn = np.maximum(r, 0), np.maximum(-r, 0)
    col = []
    for p in DIR_INIT["rsi"]:
        a, b = em("up", up, p), em("dn", dn, p)
        col.append((a - b) / (a + b + 1e-12))
    for p in DIR_INIT["dist"]:
        col.append((ref - em("ref", ref, p)) / np.sqrt(em("r2", r2, p) * p + 1e-12))
    for p in DIR_INIT["boll"]:
        m = em("ref", ref, p)
        a = 2.0 / (p + 1.0)
        from scipy.signal import lfilter
        dd = ref - np.concatenate([[ref[0]], m[:-1]])
        sd = np.sqrt(np.maximum(lfilter([(1 - a) * a], [1.0, -(1.0 - a)], dd * dd), 0))
        col.append((ref - m) / (sd + 1e-7))
    for p in DIR_INIT["flow"]:
        col.append(em("sgv", sgv, p) / (em("v", v, p) + 1e-6))
    for p in DIR_INIT["stoch"]:
        hh = hs.rolling(p, min_periods=1).max().to_numpy()
        ll = ls.rolling(p, min_periods=1).min().to_numpy()
        col.append(np.where(hh > ll, (c - ll) / np.where(hh > ll, hh - ll, 1), .5) - .5)
    for a, b in zip(DIR_INIT["va"], DIR_INIT["vb"]):
        col.append(np.log(em("r2", r2, a) + 1e-12) - np.log(em("r2", r2, b) + 1e-12))
    save("ind", np.column_stack(col))
    lv = [np.log(em("r2", r2, p) + 1e-11) for p in VAR_INIT["rv"]] + [np.log(em("rng", rng, p) + 1e-11) for p in VAR_INIT["pk"]]
    save("lvar", np.column_stack(lv + [np.log(em("v", v, p) + 1e-3) for p in VAR_INIT["vol"]]))
    minute = df["m"].to_numpy()
    ang = 2 * np.pi * (minute % 1440) / 1440.0
    dow = (minute // 1440 + 3) % 7                                    # 1970-01-01 was a Thursday; 0 = Monday
    save("clock", np.column_stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang), np.sin(3 * ang), np.cos(3 * ang), dow >= 5]))
    fut = np.full((n, len(H)), np.nan)
    for j, k in enumerate(H):
        fut[:n - k, j] = c[k:] / c[:-k] - 1.0
    save("fut", fut)
    save("futrv", np.column_stack([fut_sum(r2, k) for k in H]))
    ms = miss.astype(float)
    ok = (roll_sum(ms, 60) <= 2) & (np.nan_to_num(fut_sum(ms, 240), nan=99) <= 2)
    ok[:1500] = False
    np.save(d / "ok.npy", ok)
    np.save(d / "minute.npy", minute)
    np.save(d / "close.npy", c)
    day = pd.to_datetime(minute[[0, -1]] * 60, unit="s")
    yr = pd.to_datetime(minute * 60, unit="s").year
    print(f"{name}: {n} minutes {day[0]} .. {day[1]}, missing {miss.sum()}, usable {ok.sum()}; zero-return minutes by year: "
          + " ".join(f"{y}:{np.mean(r[yr == y] == 0):.2f}" for y in np.unique(yr)))


if __name__ == "__main__":
    for k in sys.argv[1:]:
        main(k)
