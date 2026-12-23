"""planted_indicator_v1: a market with a known answer.

The real Binance 1-minute bars are kept (their sizes, ranges, volumes, timestamps), and only the DIRECTION of each bar
is redrawn: a bar is either left as it is or mirrored in log space around the previous close. So the volatility path,
the volume and the bar shapes are the real market's, and everything the network can learn about the size of a move is
untouched. The sign of bar t is drawn from the synthetic past only:

    P(up at t) = 0.5 + kappa * w[t-1]

- rule "rsi":  w = g_P = (RSI_P - 50) / 50 in [-1, 1], one indicator. RSI_P is the family's own form: EWMAs of gains and
  losses with alpha = 2 / (P + 1). kappa > 0 is a momentum rule, kappa < 0 a contrarian one.
- rule "xor":  w = tanh(g_fast / s_fast) * tanh(g_slow / s_slow) - its mean: a COMBINATION. Up when the fast and the slow
  RSI agree, down when they disagree. Mirror the whole market and w does not change while every signed indicator flips,
  so by symmetry no single indicator, and no linear formula of indicators, carries it (up to the drift the rule itself
  creates, which calibrate_combo.py measures).
- kappa = 0 is the NULL market: the real volatility and no direction signal of any kind.

``w`` is the oracle: AUC(oracle) is the ceiling this experiment compares every forecaster with.

Mirroring: with o, h, l, c the bar's log open / high / low / close over the previous close, the mirrored bar is
(-o, -l, -h, -c). A bar whose close equals the previous close keeps no sign: the drawn sign only decides its mirroring.

Run:  python planted_market.py <binance csv> <out dir> <name> <rule> <period[,slow period]> <kappa> <seed>
Writes <out dir>/<name>.csv (the input's columns), <name>_oracle.npy (sign(kappa) * w after each bar, float32) and
<name>.json (the checks).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

#: typical size of g at a period, used only to scale the tanh of the xor rule (the rms of g in the null market)
G_RMS = {5: 0.52, 10: 0.40, 15: 0.33, 20: 0.29, 30: 0.24, 45: 0.20, 60: 0.18}


def simulate_signs(absr, rule, periods, kappa, u, centre=0.0):
    """Draw the signs in time order. ``absr``: |log return| per bar; ``u``: uniforms; ``periods``: (P,) for "rsi",
    (fast, slow) for "xor"; ``centre``: the mean of the xor product, subtracted. Returns (signs, w after each bar)."""
    n = len(absr)
    a = [2.0 / (p + 1.0) for p in periods]
    b = [1.0 - x for x in a]
    start = float(np.mean(absr[:1000])) / 2.0
    s, w_out = np.empty(n), np.empty(n)
    ar, ul = absr.tolist(), u.tolist()
    w = 0.0
    if rule == "rsi":
        (a1,), (b1,) = a, b
        gain = loss = start
        for t in range(n):
            x = ar[t]
            if ul[t] < 0.5 + kappa * w:
                gain, loss = b1 * gain + a1 * x, b1 * loss
                s[t] = 1.0
            else:
                gain, loss = b1 * gain, b1 * loss + a1 * x
                s[t] = -1.0
            tot = gain + loss
            w = (gain - loss) / tot if tot > 0.0 else 0.0
            w_out[t] = w
    elif rule == "xor":
        (a1, a2), (b1, b2) = a, b
        k1, k2 = 1.0 / G_RMS[int(periods[0])], 1.0 / G_RMS[int(periods[1])]
        g1 = l1 = g2 = l2 = start
        tanh = math.tanh
        for t in range(n):
            x = ar[t]
            if ul[t] < 0.5 + kappa * w:
                g1, l1, g2, l2 = b1 * g1 + a1 * x, b1 * l1, b2 * g2 + a2 * x, b2 * l2
                s[t] = 1.0
            else:
                g1, l1, g2, l2 = b1 * g1, b1 * l1 + a1 * x, b2 * g2, b2 * l2 + a2 * x
                s[t] = -1.0
            d1, d2 = g1 + l1, g2 + l2
            w = (tanh(k1 * (g1 - l1) / d1) * tanh(k2 * (g2 - l2) / d2) if d1 > 0.0 and d2 > 0.0 else 0.0) - centre
            w_out[t] = w
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return s, w_out


def xor_centre(absr, periods, kappa, u, steps=4):
    """The mean of the xor product on its own market (fixed point: the rule changes the path, the path the mean)."""
    c = 0.0
    for _ in range(steps):
        c = c + float(np.mean(simulate_signs(absr, "xor", periods, kappa, u, c)[1]))
    return c


def make(df, rule, periods, kappa, seed):
    """The synthetic market: a frame with the input's columns, and the oracle's score at each bar."""
    c = np.log(df["close"].to_numpy(float))
    prev = np.concatenate([[np.log(df["open"].iloc[0])], c[:-1]])
    o, h, lo, cc = (np.log(df[k].to_numpy(float)) - prev for k in ("open", "high", "low", "close"))
    u = np.random.default_rng(seed).random(len(cc))
    centre = xor_centre(np.abs(cc), periods, kappa, u) if rule == "xor" else 0.0
    s, w = simulate_signs(np.abs(cc), rule, periods, kappa, u, centre)
    own = np.where(cc < 0, -1.0, 1.0)      # flip where the drawn sign differs from the bar's own
    flip = s != own
    o2, h2 = np.where(flip, -o, o), np.where(flip, -lo, h)
    l2, c2 = np.where(flip, -h, lo), np.where(flip, -cc, cc)
    close = np.cumsum(c2) + prev[0]
    prev2 = np.concatenate([[prev[0]], close[:-1]])
    out = df.copy()
    out["open"], out["high"] = np.exp(prev2 + o2), np.exp(prev2 + h2)
    out["low"], out["close"] = np.exp(prev2 + l2), np.exp(close)
    return out, w


def checks(df, out, w):
    """The properties the design promises, measured on the made market."""
    r0 = np.diff(np.log(df["close"].to_numpy(float)))
    r1 = np.diff(np.log(out["close"].to_numpy(float)))
    hi = out["high"].to_numpy() - out[["open", "close"]].max(axis=1).to_numpy()
    lo = out[["open", "close"]].min(axis=1).to_numpy() - out["low"].to_numpy()
    tol = 1e-6 * out["close"].to_numpy()
    up, nz = r1 > 0, r1 != 0
    return dict(max_abs_size_error=float(np.max(np.abs(np.abs(r1) - np.abs(r0)))),
                bars_with_high_below_body=int((hi < -tol).sum()), bars_with_low_above_body=int((lo < -tol).sum()),
                share_up=float(up[nz].mean()), w_rms=float(np.sqrt(np.mean(w ** 2))), w_mean=float(np.mean(w)),
                realised_slope=float(np.polyfit(w[:-1][nz], up[nz].astype(float), 1)[0]),
                close_min=float(out["close"].min()), close_max=float(out["close"].max()))


if __name__ == "__main__":
    src, outdir, name, rule, periods, kappa, seed = sys.argv[1:8]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src)
    per, kap = tuple(int(p) for p in periods.split(",")), float(kappa)
    out, w = make(df, rule, per, kap, int(seed))
    out.to_csv(outdir / f"{name}.csv", index=False)
    np.save(outdir / f"{name}_oracle.npy", (np.sign(kap) * w if kap else w).astype(np.float32))
    rec = dict(name=name, source=str(src), rule=rule, periods=per, kappa=kap, seed=int(seed), **checks(df, out, w))
    (outdir / f"{name}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec))
