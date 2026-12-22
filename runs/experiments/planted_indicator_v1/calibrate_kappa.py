"""planted_indicator_v1, CPU step 1: how strong a planted signal is, and how much of it textbook periods already carry.

For each (period, kappa): simulate the signs, and on the 9 dev folds of the Binance timed layout (train 43,200 bars, OOS
14,851, the grid of nt417_overfit_s2) compute the h1 (15-bar) direction AUC on the OOS block with the 5 bps deadband of

- the ORACLE g_P (the planted RSI itself);
- a logistic fitted on the training block on the RSI at the TEXTBOOK periods 9 / 14 / 21;
- the same on a wide textbook set: normalised price-to-EMA distances and RSIs at 5, 7, 9, 10, 14, 20, 21, 28, 30, 40, 55
  (the periods the default 14 families start from);
- the single best RSI period of a scan on the training block (2..60), and which period it picks.

This says whether the experiment can tell a network that found the period from one that did not. No network runs here.
Run: python calibrate_kappa.py <binance csv> <out json>
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from planted_market import simulate_signs

H, DEADBAND = 15, 5e-4
TRAIN, VAL, CAL, OOS, GAP = 43200, 30000, 30000, 14851, 80
STARTS = ["2025-10-27T16:46:00", "2025-11-27T15:19:00", "2025-12-28T13:52:00", "2026-01-28T12:25:00",
          "2026-02-28T10:58:00", "2026-03-31T09:31:00", "2026-05-01T08:04:00", "2026-06-01T06:37:00",
          "2026-07-02T05:10:00"]
TEXTBOOK_WIDE = [5, 7, 9, 10, 14, 20, 21, 28, 30, 40, 55]


def ema(x, p):
    a = 2.0 / (p + 1.0)
    return lfilter([a], [1.0, -(1.0 - a)], x)


def rsi_g(r, p):
    up, dn = ema(np.maximum(r, 0.0), p), ema(np.maximum(-r, 0.0), p)
    tot = up + dn
    return np.where(tot > 0, (up - dn) / np.where(tot > 0, tot, 1.0), 0.0)


def main(src, out):
    df = pd.read_csv(src)
    ts = pd.to_datetime(df["timestamp"] if "timestamp" in df else df.iloc[:, 0])
    ts = ts.dt.tz_localize(None) if getattr(ts.dt, "tz", None) is not None else ts
    c = np.log(df["close"].to_numpy(float))
    r = np.diff(c, prepend=c[0])
    pos = {s: int(np.searchsorted(ts.to_numpy(), np.datetime64(s))) for s in STARTS}
    rows = []
    for period in (45.0,):
        for kappa in (0.0, 0.05, 0.10, 0.15, 0.20, -0.10, -0.20):
            u = np.random.default_rng(100).random(len(r))
            s, g = simulate_signs(np.abs(r), "rsi", (period,), kappa, u)
            x = s * np.abs(r)
            cum = np.cumsum(x)
            fut = np.full(len(x), np.nan)
            fut[:-H] = cum[H:] - cum[:-H]
            sig = np.sqrt(ema(x * x, 60)) + 1e-9
            rs = {p: rsi_g(x, p) for p in range(2, 61)}
            price = cum
            narrow = np.column_stack([rs[p] for p in (9, 14, 21)])
            wide = np.column_stack([rs[p] for p in TEXTBOOK_WIDE] +
                                   [(price - ema(price, p)) / (sig * np.sqrt(p)) for p in TEXTBOOK_WIDE])
            res = {k: [] for k in ("oracle", "rsi_textbook", "wide_textbook", "scan")}
            picks = []
            for st in STARTS:
                a = pos[st] + 60
                tr = np.arange(a, a + TRAIN)
                b = a + TRAIN + GAP + VAL + GAP + CAL + GAP
                te = np.arange(b, b + OOS)
                ytr, yte = fut[tr], fut[te]
                mtr, mte = np.abs(ytr) > DEADBAND, np.abs(yte) > DEADBAND
                sgn = 1.0 if kappa >= 0 else -1.0
                res["oracle"].append(roc_auc_score(yte[mte] > 0, sgn * g[te][mte]))
                for name, F in (("rsi_textbook", narrow), ("wide_textbook", wide)):
                    m, sd = F[tr].mean(0), F[tr].std(0) + 1e-12
                    lr = LogisticRegression(C=1.0, max_iter=300).fit(((F[tr] - m) / sd)[mtr], ytr[mtr] > 0)
                    res[name].append(roc_auc_score(yte[mte] > 0, lr.decision_function(((F[te] - m) / sd)[mte])))
                auc = np.array([roc_auc_score(ytr[mtr] > 0, rs[p][tr][mtr]) for p in range(2, 61, 2)])
                k = int(np.argmax(np.abs(auc - 0.5)))
                p = list(range(2, 61, 2))[k]
                picks.append(p)
                d = 1.0 if auc[k] >= 0.5 else -1.0
                res["scan"].append(roc_auc_score(yte[mte] > 0, d * rs[p][te][mte]))
            row = dict(period=period, kappa=kappa, g_rms=float(np.sqrt(np.mean(g ** 2))), picks=picks,
                       **{k: float(np.mean(v)) for k, v in res.items()},
                       **{k + "_sd": float(np.std(v, ddof=1)) for k, v in res.items()})
            rows.append(row)
            print(f"P={period:.0f} kappa={kappa:+.2f} g_rms={row['g_rms']:.3f} | oracle {row['oracle']:.4f} | RSI 9/14/21 "
                  f"{row['rsi_textbook']:.4f} | wide textbook {row['wide_textbook']:.4f} | scan {row['scan']:.4f} "
                  f"picks {picks}", flush=True)
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
