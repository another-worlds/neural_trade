"""horizon_s1: see SPEC.md. python run.py -> out/fit.json and calls.npz (not committed); python run.py report -> out/report.{json,txt}; python run.py null SEED DIR -> both on a market without direction."""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "10")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


R = module(EXP / "beyond_rsi_s1/run.py", "beyond_run")
HS, PEN, LONG = (15, 30, 60, 120, 240, 480, 720, 1440), (.1, 1.0, 10.0, 100.0, 1000.0), (4320, 10080, 43200)
DAY, GRID, STEP, WARM, TOP, COST, OOS = 1440, 5, 10, 45000, (.1, .02), 10.0, 14851
YEARS, FIRST = (2019, 2020, 2021, 2022, 2023, 2024, 2025), dict(bit="2016-12-31T19:00", bin="2025-10-01T00:00")


def without_direction(o, h, lo, c, v, seed):
    """The same candles, each turned upside down or not by a coin: sizes and volume stay, the direction is gone."""
    back, s = np.log(np.r_[o[0], c[:-1]]), np.random.default_rng(seed).choice((-1.0, 1.0), len(c))
    x = [np.log(k) - back for k in (o, h, lo, c)]
    x = [s * x[0], np.where(s > 0, x[1], -x[2]), np.where(s > 0, x[2], -x[1]), s * x[3]]
    base = np.log(c[0]) + np.r_[0.0, np.cumsum(x[3])[:-1]]
    return [np.exp(base + k) for k in x] + [v]


def market(p, m, seed=None):
    q = [p[f"{m}_{k}"].astype(float) for k in ("open", "high", "low", "close", "volume")]
    if seed is not None:
        q = without_direction(*q, seed)
    lc = np.log(q[3])
    minute = int(np.datetime64(FIRST[m], "m").astype(np.int64)) + np.arange(len(lc))
    A, B = R.inputs(*q, minute)
    d2 = pd.Series(np.diff(lc, prepend=lc[0]) ** 2)
    mean = lambda k: d2.rolling(k, min_periods=1).mean().to_numpy() + 1e-14  # noqa: E731
    far = [np.clip((lc - np.r_[np.full(k, lc[0]), lc[:-k]]) / np.sqrt(mean(10 * DAY) * k), -30, 30).astype(np.float32) for k in LONG]
    return dict(lc=lc, minute=minute, A=np.column_stack([A] + far), B=B, u=np.sqrt(mean(DAY)))


def answers(M, i):
    """The log price change over every horizon, counted from one minute later, in units of its usual size."""
    return np.column_stack([(M["lc"][i + 1 + h] - M["lc"][i + 1]) / (M["u"][i] * h ** .5) for h in HS])


class Fit:
    """Least squares without an intercept on the signed inputs and their products with the state; one decomposition serves all horizons and penalties."""

    def __init__(self, M, i):
        A, B = M["A"][i], M["B"][i]
        self.sd, self.mu, self.ss = A.std(0) + 1e-9, B.mean(0), B.std(0) + 1e-9
        XX, XY = 0.0, 0.0
        for j in np.array_split(i, len(i) // 20000 + 1):
            X, Y = self.columns(M, j), np.clip(answers(M, j), -3, 3)
            XX, XY = XX + X.T @ X / len(i), XY + X.T @ Y / len(i)
        e, V = np.linalg.eigh(XX)
        self.W = np.stack([V @ ((V.T @ XY) / (e + g)[:, None]) for g in PEN], 2)

    def columns(self, M, j):
        A = np.clip(M["A"][j] / self.sd, -5, 5).astype(float)
        B = np.clip((M["B"][j] - self.mu) / self.ss, -3, 3)
        return np.concatenate([A] + [A * B[:, [k]] for k in range(B.shape[1])], 1)

    def bps(self, M, t):
        """Forecast of the price change, bps: [minutes, horizons, penalties]."""
        z = np.concatenate([np.tensordot(self.columns(M, j), self.W, 1) for j in np.array_split(t, len(t) // 20000 + 1)])
        return z * (1e4 * M["u"][t][:, None] * np.sqrt(HS))[:, :, None]


def moves(M, t):
    c = np.exp(M["lc"])
    return 1e4 * np.column_stack([c[t + 1 + h] / c[t + 1] - 1 for h in HS]), 1e4 * (c[t + 1 + GRID] / c[t + 1] - 1)


def main(seed=None, out=None):
    t0, out = time.time(), Path(out or HERE / "out")
    out.mkdir(exist_ok=True, parents=True)
    _, r, p = R.ME.setup()
    b, q = market(p, "bit", seed), market(p, "bin", seed)
    print(f"inputs {time.time() - t0:.0f} s", flush=True)
    n, rsi = len(b["lc"]), R.ODD.index("rsi30")
    start = {y: int(np.datetime64(f"{y}-01-01T00:00", "m").astype(np.int64)) - int(b["minute"][0]) for y in YEARS} | {2026: n - max(HS) - 1, "bin": n}
    raw, fit, limit = {}, {}, {}
    for y in (*YEARS, "bin"):
        i = np.arange(WARM, start[y] - DAY - max(HS) - 1, STEP)
        assert i[-1] + 1 + max(HS) + DAY <= start[y]
        F = Fit(b, i)
        if y == "bin":
            t = {k: np.arange(s, s + OOS - GRID - 1, GRID) for k, s in r.C.blocks()[0]}
            raw[y] = {k: F.bps(q, x) for k, x in t.items()}
        else:
            t = np.arange(start[y], start[y + 1], GRID)
            raw[y] = F.bps(b, t)
        before = np.arange(start[y] - 365 * DAY, start[y], 60)
        limit[y] = np.quantile(np.abs(F.bps(b, before)), [1 - x for x in TOP], 0)
        fit[y] = dict(rows=len(i), t=t)
        print(f"{y}: {len(i)} training minutes, {time.time() - t0:.0f} s", flush=True)
    # the penalty of every horizon: the smallest squared error on 2019 and 2020
    old = np.concatenate([fit[y]["t"] for y in (2019, 2020)])
    Y = np.clip(answers(b, old), -3, 3)
    P = np.concatenate([raw[y] for y in (2019, 2020)]) / (1e4 * b["u"][old][:, None] * np.sqrt(HS))[:, :, None]
    r2 = 1 - ((Y[:, :, None] - P) ** 2).mean(0) / (Y ** 2).mean(0)[:, None]
    ic = (Y[:, :, None] * P).mean(0) / np.sqrt((Y ** 2).mean(0)[:, None] * (P ** 2).mean(0))
    g = r2.argmax(1)
    take = lambda z: z[:, np.arange(len(HS)), g]  # noqa: E731
    T = np.concatenate([fit[y]["t"] for y in YEARS])
    M, S = moves(b, T)
    save = dict(minute=b["minute"][T], say=np.concatenate([take(raw[y]) for y in YEARS]), move=M, step=S, rsi=b["A"][T, rsi], unit=1e4 * b["u"][T],
                year=np.concatenate([np.full(len(fit[y]["t"]), y) for y in YEARS]), limit=np.array([take(limit[y]) for y in (*YEARS, "bin")]))
    c = np.exp(q["lc"])
    for k, t in fit["bin"]["t"].items():
        s = int(t[0])
        inside = np.column_stack([np.where(t + 1 + h < s + OOS, 1e4 * (c[np.minimum(t + 1 + h, s + OOS - 1)] / c[t + 1] - 1), np.nan) for h in HS])
        save |= {f"{k}|say": take(raw["bin"][k]), f"{k}|move": inside, f"{k}|step": 1e4 * (c[t + 1 + GRID] / c[t + 1] - 1), f"{k}|rsi": q["A"][t, rsi]}
    np.savez(out / "calls.npz", **save)
    json.dump(dict(horizons=HS, penalties=PEN, r2=r2.tolist(), ic=ic.tolist(), chosen=[PEN[k] for k in g], rows={str(y): fit[y]["rows"] for y in fit}), open(out / "fit.json", "w", encoding="utf-8", newline="\n"), indent=0)
    print(f"penalties {[PEN[k] for k in g]}, {time.time() - t0:.0f} s", flush=True)


def follow(up, down, cost, short):
    """The rule with costs. up, down: the largest gain any horizon promises to a holder of coins and to a short seller, bps."""
    pos, p, need = np.zeros(len(up), np.int8), 0, 2 * cost
    for k, (a, b) in enumerate(zip(up.tolist(), down.tolist())):
        if a > need and a >= b:
            p = 1
        elif b > need and b > a:
            p = -1 if short else 0
        elif p == 1 and a <= 0 or p == -1 and b <= 0:
            p = 0
        pos[k] = p
    return pos


def account(say, step, cost, short, charge=None):
    """Net bps of every step, the position and the turnover. The position closes at the end."""
    pos = follow(say.max(1), (-say).max(1), cost, short)
    turn = np.abs(np.diff(pos.astype(float), prepend=0.0))
    turn[-1] += abs(pos[-1])
    return pos * step - (cost if charge is None else charge) * turn, pos, turn


def runs(m, days=30, n=20000):
    k = max(round(m / days), 1)
    return np.random.default_rng(0).integers(0, m - days + 1, (n, k))


def summed(X, s, days=30):
    """Sums of the columns of X over the drawn runs of days."""
    C = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(X, 0)])
    return (C[s + days] - C[s]).sum(1)


def daily(day, *cols):
    d = day - day.min()
    return np.column_stack([np.bincount(d, x, d.max() + 1) for x in cols])


def interval(x, level):
    return [float(q) for q in np.percentile(x, [50 - 50 * level, 50 + 50 * level])]


def sharpe(m, m2):
    return m / np.sqrt(np.maximum(m2 - m * m, 1e-30)) * 365 ** .5


def report(out=None):
    out = Path(out or HERE / "out")
    fit = json.load(open(out / "fit.json", encoding="utf-8"))
    with np.load(out / "calls.npz") as z:
        Z = {k: z[k] for k in z.files}
    r = module(EXP / "other_years_s3/report.py", "other_years_report")
    new, day, lev = Z["year"] >= 2021, Z["minute"] // DAY, 1 - .05 / len(HS)
    lim = {y: Z["limit"][k] for k, y in enumerate((*YEARS, "bin"))}
    bar = np.stack([np.stack([lim[y][j] for y in YEARS])[Z["year"] - YEARS[0]] for j in range(2)], 2)
    names = [k[:-4] for k in Z if k.endswith("|say")]
    J, L = dict(horizons={}, account={}, beside={}), []
    L.append(f"since 2021: {int(new.sum())} decisions on {len(np.unique(day[new]))} days; the interval of the rule is {100 * lev:.2f}%")
    L.append("horizon | penalty | 2019-20: R2, correlation | since 2021: correlation [95%] | AUC | usual move | strictest 10%: share, gross bps [rule's interval] -> verdict | without the drift | buys, sales | strictest 2% [95%] | RSI 30, strictest 10% [95%] | Binance 10% [95% t]")
    s = runs(len(np.unique(day[new])))
    for j, h in enumerate(HS):
        x, y, d, u = Z["say"][new, j], Z["move"][new, j], day[new], Z["unit"][new] * h ** .5
        a, b = x / u, np.clip(y / u, -3, 3)
        q = summed(daily(d, np.ones(len(a)), a, b, a * b, a * a, b * b), s)
        corr = lambda q: (q[..., 3] / q[..., 0] - q[..., 1] * q[..., 2] / q[..., 0] ** 2) / np.sqrt((q[..., 4] / q[..., 0] - (q[..., 1] / q[..., 0]) ** 2) * (q[..., 5] / q[..., 0] - (q[..., 2] / q[..., 0]) ** 2))  # noqa: E731
        whole = daily(d, np.ones(len(a)), a, b, a * b, a * a, b * b).sum(0)
        c = dict(value=float(corr(whole)), ci=interval(corr(q), .95))
        block = (d - d.min()) // 30
        auc = float(np.mean([r.auc(1e-4 * y[block == k], x[block == k]) for k in range(block.max())]))
        res = {}
        for name, w, sign, level in (("ten", np.abs(x) > bar[new, j, 0], np.sign(x), lev), ("two", np.abs(x) > bar[new, j, 1], np.sign(x), .95),
                                     ("rsi", np.abs(Z["rsi"][new]) >= np.quantile(np.abs(Z["rsi"][new]), .9), -np.sign(Z["rsi"][new]), .95)):
            D = daily(d, w * sign * y, w.astype(float), w * sign)
            t = summed(D, s)
            tot, k = D.sum(0), w & (sign > 0)
            res[name] = dict(share=float(w.mean()), gross=float(tot[0] / tot[1]), ci=interval(t[:, 0] / np.maximum(t[:, 1], 1), level), no_drift=float((tot[0] - tot[2] * y.mean()) / tot[1]),
                             buys=float((sign * y)[k].mean()), sales=float((sign * y)[w & (sign < 0)].mean()), bought=float(k.sum() / w.sum()))
        v = []
        for k in names:
            m, say = Z[f"{k}|move"][:, j], Z[f"{k}|say"][:, j]
            w = np.isfinite(m) & (np.abs(say) > lim["bin"][0, j])
            v.append((float((np.sign(say) * m)[w].sum()), int(w.sum())))
        v = np.array(v)
        mean, e = v[:, 0].sum() / v[:, 1].sum(), None
        e = 2.074 * np.sqrt(((v[:, 0] - mean * v[:, 1]) ** 2).sum() * len(v) / (len(v) - 1)) / v[:, 1].sum()
        ten = res["ten"]
        verdict = "PAYS" if ten["ci"][0] > 2 * COST else "does not pay" if ten["ci"][1] < 2 * COST else "cannot be said"
        J["horizons"][h] = dict(penalty=fit["chosen"][j], r2_old=max(fit["r2"][j]), ic_old=fit["ic"][j][PEN.index(fit["chosen"][j])], ic=c, auc=auc, usual=float(np.abs(y).mean()), verdict=verdict, calls=res, binance=dict(gross=float(mean), ci=[float(mean - e), float(mean + e)], calls=int(v[:, 1].sum())))
        f = lambda q: f"{q['gross']:+.1f} [{q['ci'][0]:+.1f}, {q['ci'][1]:+.1f}]"  # noqa: E731
        L.append(f"{h:5} | {fit['chosen'][j]:6} | {max(fit['r2'][j]):+.5f}, {J['horizons'][h]['ic_old']:+.3f} | {c['value']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {auc:.4f} | {np.abs(y).mean():5.0f} | {100 * ten['share']:4.1f}%, {f(ten)} -> {verdict} | {ten['no_drift']:+.1f} | {ten['buys']:+.1f}, {ten['sales']:+.1f} ({100 * ten['bought']:.0f}% buys) | {f(res['two'])} | {f(res['rsi'])} | {mean:+.1f} [{mean - e:+.1f}, {mean + e:+.1f}]")
    L += ["", "the rule with costs: buy or sell short when some horizon promises more than the round trip, leave when no horizon promises a further gain"]
    hold = daily(day[new], Z["step"][new], np.ones(new.sum()))[:, 0] / 1e4
    for name, short in (("with short sales", True), ("coins or cash", False)):
        for cost in (0.0, .5, 1.0, 2.0, 5.0, COST):
            net, pos, turn = account(Z["say"][new], Z["step"][new], cost, short)
            D = daily(day[new], net, pos * Z["step"][new], turn, np.abs(pos), pos) / np.array([1e4, 1e4, 1, 1, 1])
            x = D[:, 0]
            t = summed(np.column_stack([x, x * x, hold, hold * hold]), s) / (30 * s.shape[1])
            wealth = np.cumprod(1 + x)
            q = dict(year=float(365 * x.mean()), ci=interval(365 * t[:, 0], .975), sharpe=float(sharpe(x.mean(), (x * x).mean())), trips=float(D[:, 2].sum() / 2 / len(x) * 365), invested=float(np.abs(pos).mean()), long=float((pos > 0).mean()),
                     gross_trip=float(1e4 * D[:, 1].sum() / max(D[:, 2].sum() / 2, 1)), fall=float((1 - wealth / np.maximum.accumulate(wealth)).max()), more=float(sharpe(x.mean(), (x * x).mean()) - sharpe(hold.mean(), (hold * hold).mean())),
                     more_ci=interval(sharpe(t[:, 0], t[:, 1]) - sharpe(t[:, 2], t[:, 3]), .975), years={int(y): float(net[Z["year"][new] == y].sum() / 100) for y in YEARS[2:]})
            J["account"][f"{name}, {cost}"] = q
            L.append(f"  {name:16} {cost:4} bps a side: {100 * q['year']:+7.1f}% a year [{100 * q['ci'][0]:+.1f}, {100 * q['ci'][1]:+.1f}] | Sharpe {q['sharpe']:+.2f}, against holding {q['more']:+.2f} [{q['more_ci'][0]:+.2f}, {q['more_ci'][1]:+.2f}] | {q['trips']:.0f} round trips a year, {q['gross_trip']:+.1f} bps gross each | in the market {100 * q['invested']:.0f}%, long {100 * q['long']:.0f}% | deepest fall {100 * q['fall']:.0f}% | "
                     + " ".join(f"{y}: {v:+.0f}%" for y, v in q["years"].items()))
    J["hold"] = dict(year=float(365 * hold.mean()), sharpe=float(sharpe(hold.mean(), (hold * hold).mean())))
    a, b = J["account"][f"with short sales, {COST}"], J["account"][f"coins or cash, {COST}"]
    J["rules"] = dict(Z2=a["ci"][0] > 0, Z3=b["more_ci"][0] > 0, Z1=[h for h, q in J["horizons"].items() if q["verdict"] == "PAYS"])
    L.append(f"  holding bitcoin: {100 * J['hold']['year']:+.1f}% a year (sum of days), Sharpe {J['hold']['sharpe']:+.2f}")
    L.append(f"Z1: horizons that pay: {J['rules']['Z1'] or 'none'}; Z2 (the account with short sales earns at 10 bps a side): {'HOLDS' if J['rules']['Z2'] else 'does not hold'}; Z3 (coins or cash better than holding): {'HOLDS' if J['rules']['Z3'] else 'does not hold'}")
    v = np.array([(lambda q: (q[0].sum(), q[2].sum()))(account(Z[f"{k}|say"], Z[f"{k}|step"], COST, True)) for k in names])
    J["beside"]["binance account"] = dict(net_bps=float(v[:, 0].sum()), trips=float(v[:, 1].sum() / 2), blocks_up=int((v[:, 0] > 0).sum()), blocks_traded=int((v[:, 1] > 0).sum()))
    L.append(f"  23 Binance blocks (237 days), with short sales, 10 bps a side: {v[:, 0].sum() / 100:+.1f}% in all, {v[:, 1].sum() / 2:.0f} round trips in {int((v[:, 1] > 0).sum())} blocks, up in {int((v[:, 0] > 0).sum())}")
    early = Z["year"] < 2021
    for short in (True, False):
        net, pos, turn = account(Z["say"][early], Z["step"][early], COST, short)
        J["beside"][f"2019-20, {'with short sales' if short else 'coins or cash'}"] = dict(year=float(net.sum() / 1e4 / 2), trips=float(turn.sum() / 4))
        L.append(f"  2019 and 2020 (the penalties were chosen there), {'with short sales' if short else 'coins or cash'}: {net.sum() / 200:+.1f}% a year, {turn.sum() / 4:.0f} round trips a year")
    (out / "report.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(J, open(out / "report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1:2] == ["null"]:
        main(int(sys.argv[2]), sys.argv[3])
        report(sys.argv[3])
    elif "report" in sys.argv:
        report()
    else:
        main()
