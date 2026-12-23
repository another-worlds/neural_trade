"""planted_state_s2: the planted market of planted_indicator_v1 with a rule that turns over with the price. See SPEC.md.

    P(up at t) = 0.5 + kappa * w[t-1],   w = tanh(g15 / 0.33) * (z - c),   z = tanh(log(m10 / m50) / s)

g15 is the RSI of 15 minutes on a scale from -1 to 1; m10 and m50 are the mean sizes of the last 10 and 50 one-minute moves, which the redrawing of the directions leaves as they are; s is the spread of
log(m10 / m50) over the file; c makes w uncorrelated with g15 itself (not with its sign: -0.18), and the 29 signed indicators together do carry half of the rule (out/refs.json). In words: when the last ten minutes were livelier than the last fifty, follow the
RSI, when they were calmer, go against it. Turn the market over and w turns over too.

    python market.py try              the ceiling at a few strengths, on a draw of its own (seed 100)
    python market.py make <kappa>     S20.csv, S20_oracle.npy, S20.json in the folder of the planted markets (seed 2005)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "planted_indicator_v1"
sys.path.insert(0, str(OLD))
from planted_market import G_RMS, checks  # noqa: E402

SOURCE = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
OUT = Path("D:/Разобрать/nt/nt_hyp_data/planted")
FOLDS, NAME = (-9, -7, -5, -3), "S20"


def state(absr):
    m = [pd.Series(absr).rolling(n, min_periods=1).mean().to_numpy() for n in (10, 50)]
    a = np.log((m[0] + 1e-9) / (m[1] + 1e-9))
    return np.tanh((a - a[1000:].mean()) / a[1000:].std())


def draw(absr, z, kappa, u, c):
    """The signs in time order, and w and g15 after each bar."""
    a, k = 2 / 16, 1 / G_RMS[15]
    b, g = 1 - a, float(np.mean(absr[:1000])) / 2
    n, w, tanh = len(absr), 0.0, math.tanh
    lo, s, W, G = g, np.empty(n), np.empty(n), np.empty(n)
    ar, ul, zl = absr.tolist(), u.tolist(), z.tolist()
    for t in range(n):
        x = ar[t]
        if ul[t] < .5 + kappa * w:
            g, lo, s[t] = b * g + a * x, b * lo, 1.0
        else:
            g, lo, s[t] = b * g, b * lo + a * x, -1.0
        q = (g - lo) / (g + lo) if g + lo > 0 else 0.0
        w = tanh(k * q) * (zl[t] - c)
        W[t], G[t] = w, q
    return s, W, G


def centre(absr, z, kappa, u, steps=5):
    c = 0.0
    for _ in range(steps):
        _, W, G = draw(absr, z, kappa, u, c)
        T = np.tanh(G / G_RMS[15])
        c += float((G * W).sum() / (G * T).sum())
    return c


def blocks():
    """The test bars of the four folds, as the cells of planted_indicator_v1 had them."""
    return {f: np.load(OLD / "ref_scores" / f"X20_f{f}.npz")["anchor"].astype(int) for f in FOLDS}


def ceiling(lc, w):
    from analyse import fast_auc
    out = []
    for te in blocks().values():
        y = [lc[te + h] - lc[te] for h in (10, 15, 20)]
        out.append(np.mean([fast_auc(v[np.abs(v) > 5e-4] > 0, w[te][np.abs(v) > 5e-4]) for v in y]))
    return out


if __name__ == "__main__":
    df = pd.read_csv(SOURCE)
    c = np.log(df["close"].to_numpy(float))
    prev = np.concatenate([[np.log(df["open"].iloc[0])], c[:-1]])
    o, h, lo, cc = (np.log(df[k].to_numpy(float)) - prev for k in ("open", "high", "low", "close"))
    absr = np.abs(cc)
    z = state(absr)
    if sys.argv[1] == "try":
        u = np.random.default_rng(100).random(len(cc))
        for kappa in (.2, .25, .3, .33, .35):
            m = centre(absr, z, kappa, u)
            s, w, g = draw(absr, z, kappa, u, m)
            q = ceiling(np.cumsum(s * absr), w)
            print(f"kappa {kappa}: centre {m:+.3f}, ceiling {np.mean(q):.4f} ({' '.join(f'{x:.4f}' for x in q)}), correlation of w with g15 {np.corrcoef(w, g)[0, 1]:+.4f}, ceiling of g15 alone {np.mean(ceiling(np.cumsum(s * absr), g)):.4f}, largest |w| {np.abs(w).max():.2f}", flush=True)
    else:
        kappa, u = float(sys.argv[2]), np.random.default_rng(2005).random(len(cc))
        m = centre(absr, z, kappa, u)
        s, w, g = draw(absr, z, kappa, u, m)
        flip = s != np.where(cc < 0, -1.0, 1.0)
        o2, h2, l2, c2 = np.where(flip, -o, o), np.where(flip, -lo, h), np.where(flip, -h, lo), np.where(flip, -cc, cc)
        close = np.cumsum(c2) + prev[0]
        p2 = np.concatenate([[prev[0]], close[:-1]])
        out = df.copy()
        out["open"], out["high"], out["low"], out["close"] = np.exp(p2 + o2), np.exp(p2 + h2), np.exp(p2 + l2), np.exp(close)
        out.to_csv(OUT / f"{NAME}.csv", index=False)
        np.save(OUT / f"{NAME}_oracle.npy", w.astype(np.float32))
        rec = dict(name=NAME, rule="tanh(rsi15 / 0.33) * (tanh(log(m10 / m50) / s) - c)", kappa=kappa, seed=2005, centre=m, corr_w_g15=float(np.corrcoef(w, g)[0, 1]), **checks(df, out, w))
        json.dump(rec, open(HERE / "out" / f"{NAME}.json", "w", encoding="utf-8", newline="\n"), indent=1)
        print(json.dumps(rec, indent=1))
