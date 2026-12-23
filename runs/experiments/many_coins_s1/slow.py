"""many_coins_s1, part 1: days (SPEC.md).

    python slow.py <data folder>        -> out/slow.json, out/slow.txt
    python slow.py <data folder> cut    -> positions decided before a day must not change when everything after it is cut off"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DAY0 = np.datetime64("2017-08-17", "D")
N, OLD, WINDOW, COST, BAND, WILD = 20, 120, 90, 10e-4, .2, .6
LOOK, TREND, AHEAD, PENALTY = (5, 10, 20, 40, 80, 160), (10, 20, 40, 80, 160), 5, 1.0
YEARS, DRAWS, RUN = range(2020, 2026), 10000, 30
RULES = {"D1": ("trend, each coin", "trend, bitcoin"), "D2": ("learned, bitcoin and the others", "learned, bitcoin"), "D3": ("learned, each coin", "learned, bitcoin"),
         "D4": ("learned, each coin, a model on top", "learned, each coin"), "D5": ("learned, each coin, a model on top", "hold the market")}


def at(day):
    return int((np.datetime64(day, "D") - DAY0).astype(int))


class Market:
    """Every coin as its own column; one that stood still for two days or more goes on as a new column."""

    def __init__(self, folder, cut=None):
        with np.load(Path(folder) / "daily.npz") as z:
            names, o, c, q = z["names"], z["open"][:cut], z["close"][:cut], z["turnover"][:cut]
        self.names, cols = [], []
        for i, n in enumerate(names):
            t = np.nonzero(np.isfinite(c[:, i]))[0]
            for k, p in enumerate(np.split(t, np.nonzero(np.diff(t) > 2)[0] + 1)):
                if len(p) >= OLD:
                    a, b = p[0], p[-1]
                    x = pd.DataFrame(dict(o=o[a:b + 1, i], c=c[a:b + 1, i], q=q[a:b + 1, i]))
                    x["c"] = x["c"].ffill()
                    x["o"] = x["o"].fillna(x["c"])
                    y = np.full((len(c), 3), np.nan)
                    y[a:b + 1] = x.fillna(0.0).to_numpy()
                    cols.append(y)
                    self.names.append(str(n) + "'" * k)
        X = np.stack(cols, 1)
        self.o, self.c, self.q = X[:, :, 0], X[:, :, 1], X[:, :, 2]
        self.days, self.btc = len(self.c), self.names.index("BTC")
        live = np.isfinite(self.c)
        # the price at which a decision of day t is filled is price[t + 1]; after the last day a coin is sold at its last close
        self.price = np.full((self.days + 1, len(self.names)), np.nan)
        self.price[:-1] = self.o
        last = self.days - 1 - live[::-1].argmax(0)
        self.price[last + 1, np.arange(len(last))] = self.c[last, np.arange(len(last))]
        self.gain = np.zeros_like(self.c)                                       # what a position decided on day t earns, from one open to the next
        self.gain[:-1] = np.nan_to_num(self.price[2:] / self.price[1:-1] - 1)
        self.member = np.zeros_like(live)                                       # who may be held from the open of day t + 1
        month = (DAY0 + np.arange(self.days + 1)).astype("datetime64[M]")
        for m in np.unique(month):
            d = np.nonzero(month == m)[0]
            i = int(d[0])                                                        # the list is made at the close of day i - 1
            if i < WINDOW or month[i - 1] == m:
                continue
            ok = live[i - 1] & (live[:i].sum(0) >= OLD)
            size = np.where(ok, np.median(np.nan_to_num(self.q[i - WINDOW:i]), 0), -1.0)
            best = np.argsort(-size, kind="stable")[:N]
            self.member[np.ix_(d - 1, best[size[best] > 0])] = True
        self.member &= live                                                      # not after its last day
        self.lc = np.log(self.c)
        self.sd, self.z = self.signals(self.lc)
        r = np.zeros_like(self.c)
        r[1:] = np.nan_to_num(self.c[1:] / self.c[:-1] - 1)
        held = np.r_[np.zeros((1, len(self.names)), bool), self.member[:-1]]
        self.index = np.cumsum(np.log1p((r * held).sum(1) / np.maximum(held.sum(1), 1)))[:, None]
        self.isd, self.iz = self.signals(self.index)

    @staticmethod
    def signals(lc):
        r2 = pd.DataFrame(lc).diff() ** 2
        sd = np.sqrt(r2.ewm(halflife=30, min_periods=20).mean().to_numpy())
        z = np.full((*lc.shape, len(LOOK)), np.nan)
        for k, n in enumerate(LOOK):
            z[n:, :, k] = (lc[n:] - lc[:-n]) / (sd[n:] * n ** .5)
        return sd, z


def trend(z):
    k = [LOOK.index(n) for n in TREND]
    x = np.clip(z[:, :, k], -1.5, 1.5) / 1.5
    n = np.isfinite(x).sum(2)
    return np.nansum(x, 2) / np.maximum(n, 1)


def calm(sd):
    return np.minimum(1.0, WILD / np.nan_to_num(sd * 365 ** .5, nan=np.inf))


def lazy(target):
    """Positions that move only when they are off by a fifth of a full one, or must go."""
    held, cur = np.zeros_like(target), np.zeros(target.shape[1])
    for t, x in enumerate(target):
        cur = np.where((np.abs(x - cur) > BAND) | (x == 0), x, cur)
        held[t] = cur
    return held


def ridge(X, y):
    return np.linalg.solve(X.T @ X / len(X) + PENALTY * np.eye(X.shape[1]), X.T @ y / len(X))


def forecasts(M, X, rows, first):
    """[days, coins]: each year's forecasts by a ridge on all earlier days whose answers are known; and the size of a large forecast."""
    f = np.where(np.isfinite(M.price), M.price, np.nan)
    f = np.log(pd.DataFrame(f).ffill().to_numpy())                               # a coin that is gone keeps its last price
    y = np.full_like(M.c, np.nan)
    n = M.days - AHEAD
    y[:n] = np.clip((f[1 + AHEAD:M.days + 1] - f[1:n + 1]) / (M.sd[:n] * AHEAD ** .5), -3, 3)
    ok = rows & np.isfinite(y) & np.isfinite(M.sd)
    out, large = np.zeros_like(M.c), np.ones(M.days)
    for year in range(first, 2026):
        a, b = at(f"{year}-01-01") - 1, at(f"{year + 1}-01-01") - 1               # decisions from the last close of the old year on
        if a >= M.days:
            break
        t = ok.copy()
        t[max(a - AHEAD, 0):] = False                                             # the answer of day t is known at the open of t + 1 + AHEAD
        w = ridge(X[t], y[t])
        out[a:b] = X[a:b] @ w
        large[a:b] = np.quantile(np.abs(X[t] @ w), .9)
    return out, large


def book(M):
    """Name -> positions decided on each day, [days, coins], as parts of the money."""
    m, n, B = M.member, np.maximum(M.member.sum(1, keepdims=True), 1), M.btc
    only = np.zeros_like(m)
    only[:, B] = m[:, B]
    z = np.nan_to_num(np.clip(M.z, -4, 4))
    iz = np.nan_to_num(np.clip(M.iz, -4, 4))
    s, long = trend(M.z), lambda x: np.maximum(x, 0.0)
    W = {"hold bitcoin": only.astype(float), "hold the market": m / n}
    W["trend, bitcoin"] = lazy(long(s) * calm(M.sd) * only)
    W["trend, the market as one"] = lazy(long(trend(M.iz)) * calm(M.isd)) * m / n
    W["trend, each coin"] = lazy(long(s) * calm(M.sd) * m) / n
    crowd = (s * m).sum(1, keepdims=True) / n
    W["bitcoin by the crowd"] = lazy(long(crowd) * calm(M.sd) * only)
    start = np.zeros_like(m)
    start[at("2018-01-01"):] = True
    size = lambda g, big, who: lazy(np.clip(g / big[:, None], 0, 1) * calm(M.sd) * who)  # noqa: E731
    btc = np.zeros_like(m)
    btc[:, B] = np.isfinite(M.sd[:, B])
    W["learned, bitcoin"] = size(*forecasts(M, z, btc, 2020), only)
    share = (np.sign(z[:, :, LOOK.index(20)]) * m).sum(1, keepdims=True) / n
    wide = np.concatenate([z, np.broadcast_to(iz, z.shape), np.broadcast_to(share[:, :, None], (*m.shape, 1))], 2)
    W["learned, bitcoin and the others"] = size(*forecasts(M, wide, btc & start, 2020), only)
    g, big = forecasts(M, z, m & start, 2019)
    W["learned, each coin"] = size(g, big, m) / n
    top = np.stack([g, np.broadcast_to(g[:, [B]], g.shape), np.broadcast_to((g * m).sum(1, keepdims=True) / n, g.shape)], 2)
    seen = m.copy()
    seen[:at("2019-01-01") - 1] = False                                           # forecasts for days the first formula had not seen
    spread = np.sqrt((top[: at("2020-01-01") - 1 - AHEAD][seen[: at("2020-01-01") - 1 - AHEAD]] ** 2).mean(0))
    W["learned, each coin, a model on top"] = size(*forecasts(M, top / spread, seen, 2020), m) / n
    return W


def account(M, w, cost=COST, wait=0):
    if wait:
        w = np.r_[np.zeros((wait, w.shape[1])), w[:-wait]] * np.isfinite(M.c)
    a, none = at("2020-01-01") - 1, np.zeros((1, w.shape[1]))
    w, g = np.r_[none, w[a:]], np.r_[none, M.gain[a:]]
    r = (w * g).sum(1)
    turn = np.abs(w[1:] - w[:-1] * (1 + g[:-1]) / (1 + r[:-1])[:, None]).sum(1)    # what prices moved is brought back every day, and paid for
    return r[1:] - cost * turn, turn, w[1:].sum(1)


def sharpe(x, axis=-1):
    return x.mean(axis) / x.std(axis) * 365 ** .5


def draws(n):
    k = n // RUN + 1
    i = np.random.default_rng(0).integers(0, n - RUN + 1, (DRAWS, k))
    return (i[:, :, None] + np.arange(RUN)).reshape(DRAWS, -1)[:, :n]


def main(folder):
    M = Market(folder)
    W = book(M)
    a = at("2020-01-01") - 1
    year = (DAY0 + np.arange(a + 1, M.days + 1)).astype("datetime64[Y]").astype(int) + 1970
    X = {k: account(M, w) for k, w in W.items()}
    n = len(X["hold bitcoin"][0])
    i = draws(n)
    S = {k: sharpe(x[0][i]) for k, x in X.items()}
    out, L = dict(rows={}, rules={}), []
    L.append(f"{len(M.names)} coins and parts of coins; {n} days from 2020-01-01 to 2025-07-20; the market of a month: {int(M.member[a:].sum(1).min())} to {int(M.member[a:].sum(1).max())} coins, {len(set(np.nonzero(M.member[a:].any(0))[0]))} different ones")
    for k, (x, turn, inside) in X.items():
        eq = np.cumprod(1 + x)
        q = dict(sharpe=float(sharpe(x)), ci=[float(v) for v in np.percentile(S[k], [2.5, 97.5])], year=float(eq[-1] ** (365 / n) - 1), fall=float((1 - eq / np.maximum.accumulate(np.maximum(eq, 1))).max()), turnover=float(turn.sum() / n * 365),
                 invested=float(inside.mean()), free=float(sharpe(account(M, W[k], 0.0)[0])), dear=float(sharpe(account(M, W[k], 2 * COST)[0])), late=float(sharpe(account(M, W[k], COST, 1)[0])),
                 years={int(y): float(np.prod(1 + x[year == y]) - 1) for y in YEARS})
        out["rows"][k] = q
        L.append(f"{k:36} Sharpe {q['sharpe']:+.2f} [{q['ci'][0]:+.2f}, {q['ci'][1]:+.2f}] | a year {100 * q['year']:+6.1f}% | deepest fall {100 * q['fall']:3.0f}% | turnover {q['turnover']:5.1f} | invested {100 * q['invested']:3.0f}% | Sharpe at 0 / 20 bps {q['free']:+.2f} / {q['dear']:+.2f}, a day late {q['late']:+.2f} | "
                 + " ".join(f"{y}: {100 * v:+.0f}%" for y, v in q["years"].items()))
    for r, (p, q) in RULES.items():
        d = S[p] - S[q]
        out["rules"][r] = dict(better=p, than=q, diff=out["rows"][p]["sharpe"] - out["rows"][q]["sharpe"], ci=[float(v) for v in np.percentile(d, [2.5, 97.5])], p=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / DRAWS)))
        L.append(f"{r}: {p} - {q}: {out['rules'][r]['diff']:+.2f} [{out['rules'][r]['ci'][0]:+.2f}, {out['rules'][r]['ci'][1]:+.2f}], p {out['rules'][r]['p']:.3f}")
    out["beside"] = {f"{k} - {b}": dict(diff=out["rows"][k]["sharpe"] - out["rows"][b]["sharpe"], ci=[float(v) for v in np.percentile(S[k] - S[b], [2.5, 97.5])]) for k in W for b in ("hold bitcoin", "hold the market") if k != b}
    jumps = np.abs(np.diff(M.lc, axis=0)) * M.member[:-1]
    out["jumps"] = [(M.names[j], str(DAY0 + t + 1), float(np.exp(M.lc[t + 1, j] - M.lc[t, j]) - 1)) for t, j in np.argwhere(np.nan_to_num(jumps) > np.log(2.5))]
    L.append(f"days on which a coin of the market moved by more than 2.5 times: {out['jumps']}")
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/slow.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (HERE / "out/slow.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    np.savez(HERE / "out/slow_days.npz", day=(DAY0 + np.arange(a + 1, M.days + 1)).astype(str), **{k: v[0] for k, v in X.items()})
    print("\n".join(L))


def cut(folder):
    whole, worst = book(Market(folder)), 0.0
    for day in ("2021-05-19", "2022-11-09", "2024-08-05"):
        k = at(day)
        M = Market(folder, k)
        part = book(M)
        names = Market(folder).names
        col = [names.index(n) for n in M.names]
        for name, w in part.items():
            rest = np.ones(len(names), bool)
            rest[col] = False
            worst = max(worst, np.abs(whole[name][:k][:, col] - w).max(), np.abs(whole[name][:k][:, rest]).max())
    print(f"largest change of a position decided before the cut: {worst:.1e}")
    assert worst < 1e-9


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cut(sys.argv[1]) if "cut" in sys.argv else main(sys.argv[1])
