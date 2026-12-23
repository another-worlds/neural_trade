"""Is the downloaded history the right market on the right clock? Three comparisons, no forecast and no rule scored.

    python -I check.py <data folder> <folder of the later Binance file> <prices.npz of the night>

1. June 2025, which another session downloaded in October 2026: every number must be the same.
2. The later Binance file must begin in the minute after the last one here (times only: these days are closed).
3. Bitstamp BTC/USD, whose clock the project had to repair (NT-308): in every month the two exchanges' one-minute returns
   must agree best without a shift. The search goes six hours to both sides, so an hour lost to summer time would show.
   The last column is the correlation of their moves over 15 minutes: how far the same day on the other exchange is the
   same evidence.
Only days before 2025-07-21 are compared by price. Writes out/check.json beside this file."""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
BIT0, SIDE = np.datetime64("2016-12-31T19:00", "m"), 360


def bars(path):
    t = pd.read_csv(path, float_precision="round_trip")
    return t, t["timestamp"].to_numpy().astype("datetime64[m]")


def on_grid(minute, close, a, n):
    """Closes on every minute from a on; a missing minute keeps the last close."""
    x = np.full(n, np.nan)
    i = (minute - a).astype("int64")
    ok = (i >= 0) & (i < n)
    x[i[ok]] = close[ok]
    return pd.Series(x).ffill().to_numpy()


def shifts(x, y):
    """Correlation of x[t] with y[t + k] for k = -SIDE .. SIDE."""
    x, y = x - x.mean(), y - y.mean()
    n = len(x)
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.conj(np.fft.rfft(x, size)) * np.fft.rfft(y, size), size)
    return np.r_[c[-SIDE:], c[:SIDE + 1]] / (n * x.std() * y.std())


def main(data, later, night):
    out = {}
    t, minute = bars(data / "BTCUSDT_1m_2017-08-17_2025-07-20.csv")
    assert minute[-1] == np.datetime64("2025-07-20T23:59") and (np.diff(minute.astype("int64")) > 0).all()

    june, at = bars(later / "BTCUSDT_1m_2025-06.csv")
    mine = t[(minute >= at[0]) & (minute <= at[-1])].reset_index(drop=True)
    out["june_2025"] = dict(rows=len(june), same=bool(mine.equals(june[mine.columns])))

    end = pd.read_csv(data / "closed/BTCUSDT_1m_2025-07-21_2025-09-30.csv", usecols=["timestamp"])["timestamp"]
    begin = pd.read_csv(later / "BTCUSDT_1m_2025-10_onward.csv", usecols=["timestamp"], nrows=1)["timestamp"]
    step = np.datetime64(begin.iloc[0], "m") - np.datetime64(end.iloc[-1], "m")
    out["later_file"] = dict(last_here=end.iloc[-1], first_there=begin.iloc[0], minutes_between=int(step.astype(int)),
                             closed_rows=len(end), closed_begins=end.iloc[0])

    with np.load(night) as z:
        bit = z["bit_close"]
    n = len(bit)
    mine = on_grid(minute, t["close"].to_numpy(), BIT0, n)
    when = BIT0 + np.arange(n)
    rows = []
    for m in pd.period_range("2017-09", "2025-07", freq="M"):
        a, b = (np.datetime64(str(x), "m") for x in (m, m + 1))
        i = np.nonzero((when >= a) & (when < b))[0]
        x, y = np.diff(np.log(mine[i])), np.diff(np.log(bit[i]))
        c = shifts(x, y)
        k = int(c.argmax()) - SIDE
        far = [np.log(q[i][15:] / q[i][:-15]) for q in (mine, bit)]
        rows.append(dict(month=str(m), best=k, at_0=round(float(c[SIDE]), 3), before=round(float(c[SIDE - 1]), 3),
                         after=round(float(c[SIDE + 1]), 3), moves_15=round(float(np.corrcoef(*far)[0, 1]), 4),
                         premium_bps=round(float(np.median(bit[i] / mine[i] - 1)) * 1e4, 1)))
    r = pd.DataFrame(rows)
    out["bitstamp"] = dict(months=len(r), best_without_a_shift=int((r.best == 0).sum()),
                           others=r[r.best != 0].to_dict("records"), by_month=rows)
    r["year"] = r.month.str[:4]
    print({k: v for k, v in out.items() if k != "bitstamp"})
    print({k: v for k, v in out["bitstamp"].items() if k != "by_month"})
    print(r.groupby("year")[["at_0", "before", "after", "premium_bps", "moves_15"]].agg(["min", "median", "max"]).to_string())
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out" / "check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(*map(pathlib.Path, sys.argv[1:4]))
