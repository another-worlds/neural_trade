"""many_coins_s1, part 2: minutes (SPEC.md).

    python fast.py <data folder>           -> <data folder>/fast_scores.npz (not committed): every forecast, made for a quarter by formulas that had not seen it
    python fast.py <data folder> report    -> out/fast.json, out/fast.txt
    python fast.py <data folder> cut       -> forecasts made before June 2021 must not change when everything after it is cut off"""
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "12")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DAY, STEP, WARM, HS, MOVE, HALF, PENALTY = 1440, 10, 45000, (15, 60, 240, 1440), 5e-4, 365.0, 1.0
LONG, LATE, COST = (4320, 10080, 43200), max(HS) + 1, 10.0
FORMS = ("alone", "with the others", "one for all", "a model on top")


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


F = module(EXP / "direction_formula_s1/direction_formula.py", "direction_formula")


def minute(day):
    return int(np.datetime64(day, "m").astype(np.int64))


FIRST, END = minute("2018-11-01"), minute("2025-07-21")
QUARTERS = [minute(f"{y}-{m:02d}-01") for y in range(2019, 2026) for m in (1, 4, 7, 10) if (y, m) <= (2025, 7)] + [END]
YEAR = {y: minute(f"{y}-01-01") for y in range(2019, 2026)} | {2026: END}


def year_of(m):
    return max(v for v in list(YEAR)[:-1] if YEAR[v] <= m)


def prepare(job):
    """One coin on every tenth minute: signed inputs, state, the later moves, the step of an account, the usual size. A pause of more than two days ends a coin; what comes after it is another one."""
    folder, coin, until = job
    with np.load(Path(folder) / f"minute/{coin}.npz") as z:
        bars = z["bars"][:until].astype(float)
    have, out = np.nonzero(np.isfinite(bars[:, 3]))[0], []
    for k, p in enumerate(np.split(have, np.nonzero(np.diff(have) > 2 * DAY)[0] + 1)):
        a, b = p[0], p[-1] + 1
        if b - a < WARM + 2 * DAY:
            continue
        x = pd.DataFrame(bars[a:b], columns=list("ohlcv"))
        x["c"], x["v"] = x["c"].ffill(), x["v"].fillna(0.0)
        for n in "ohl":
            x[n] = x[n].fillna(x["c"])
        q, now = [x[n].to_numpy() for n in "ohlcv"], FIRST + np.arange(a, b)
        A, B = F.inputs(*q, now)
        c, lc = q[3], np.log(q[3])
        d2 = pd.Series(np.diff(lc, prepend=lc[0]) ** 2)
        mean = lambda n: d2.rolling(n, min_periods=1).mean().to_numpy() + 1e-14  # noqa: E731, B023
        t = np.arange(WARM + (-now[WARM]) % STEP, b - a - 1, STEP)
        far = np.column_stack([np.clip((lc[t] - lc[t - n]) / np.sqrt(mean(10 * DAY)[t] * n), -30, 30) for n in LONG])
        end = len(c) - 1
        move = np.column_stack([np.where(t + 1 + h <= end, c[np.minimum(t + 1 + h, end)] / c[t + 1] - 1, np.nan) for h in HS])
        out.append(dict(minute=now[t], part=np.full(len(t), k), A=np.column_stack([A[t], far]).astype(np.float32), B=B[t], move=move.astype(np.float32),
                        step=(c[np.minimum(t + 1 + STEP, end)] / c[t + 1] - 1).astype(np.float32), unit=np.sqrt(mean(DAY)[t]).astype(np.float32)))
    return coin, {n: np.concatenate([q[n] for q in out]) for n in out[0]} if out else None


def cross(A, Z):
    """Every signed input times one and times every input of the state."""
    return (Z[:, :, None] * A[:, None, :]).reshape(len(A), -1)


def solve(XX, Xy, weight):
    return np.linalg.solve(XX / weight + PENALTY * np.eye(len(Xy)), Xy / weight)


def main(folder, until=None, save=True, job=prepare):
    t0, folder, last = time.time(), Path(folder), END if until is None else FIRST + until
    plan = {int(y): [n for n, _ in p] for y, p in json.loads((folder / "plan.json").read_text(encoding="utf-8")).items() if YEAR[int(y)] < last}
    names = sorted({n for p in plan.values() for n in p})
    with ProcessPoolExecutor(5) as ex:
        D = dict(ex.map(job, [(str(folder), n, until) for n in names]))
    print(f"inputs of {len(names)} coins, {time.time() - t0:.0f} s", flush=True)
    # one scale for all coins: the leaders of 2019 in 2019
    old = [(D[n], slice(*np.searchsorted(D[n]["minute"], [YEAR[2019], YEAR[2020]]))) for n in plan[2019]]
    A, B = (np.concatenate([d[k][s] for d, s in old]).astype(float) for k in "AB")
    signed, mid, state = A.std(0) + 1e-9, B.mean(0), B.std(0) + 1e-9
    T0, G = YEAR[2019], (END - YEAR[2019]) // STEP
    total, count, mine = np.zeros((G, len(signed)), np.float32), np.zeros(G, np.float32), {}
    for d in D.values():
        d["X"] = np.clip(d.pop("A") / signed, -5, 5).astype(np.float32)
        d["Z"] = np.column_stack([np.ones(len(d["B"])), np.clip((d.pop("B") - mid) / state, -3, 3)]).astype(np.float32)
    for y, p in plan.items():
        for n in p:
            d = D[n]
            i = np.arange(*np.searchsorted(d["minute"], [YEAR[y], YEAR[y + 1]]))
            if len(i):
                i = i[d["part"][i] == d["part"][i[0]]]                 # the coin that led at the start of the year, not one that came back under its name
            mine[y, n] = i
            g = (d["minute"][i] - T0) // STEP
            total[g] += d["X"][i]
            count[g] += 1

    def columns(n, i, y):
        d = D[n]
        g, own = (d["minute"][i] - T0) // STEP, np.isin(i, mine[y, n]) if (y, n) in mine else np.zeros(len(i), bool)
        rest = (total[g] - own[:, None] * d["X"][i]) / np.maximum(count[g] - own, 1)[:, None]
        return np.concatenate([cross(d["X"][i], d["Z"][i]), cross(rest, d["Z"][i])], 1)

    P = len(signed) * (len(mid) + 1)
    XX, Xy, W = {n: np.zeros((len(HS), 2 * P, 2 * P), np.float32) for n in names}, {n: np.zeros((len(HS), 2 * P)) for n in names}, {n: np.zeros(len(HS)) for n in names}
    out = {}
    for y in [v for v in plan if v >= 2020]:
        n, m = len(plan[y]), (YEAR[y + 1] - YEAR[y]) // STEP
        out[y] = {k: np.full((n, m, len(HS)), np.nan, np.float32) for k in (*FORMS, "move")} | {k: np.full((n, m), np.nan, np.float32) for k in ("step", "unit")}
        for j, c in enumerate(plan[y]):
            i = mine[y, c]
            g = (D[c]["minute"][i] - YEAR[y]) // STEP
            for k in ("move", "step", "unit"):
                out[y][k][j, g] = D[c][k][i]
    for q0, now, then in zip(QUARTERS[:-2], QUARTERS[1:-1], QUARTERS[2:]):
        if now >= last:
            break
        y0, y = year_of(q0), year_of(now)
        for n in names:
            d = D[n]
            for s in (XX, Xy, W):
                s[n] *= .5 ** ((now - q0) / DAY / HALF)
            a = q0 - LATE if q0 > YEAR[2019] else q0 - 1
            for v, (lo, hi) in {y0 - 1: (a, YEAR[y0] - 1), y0: (max(a, YEAR[y0] - 1), now - LATE)}.items():         # answers known at ``now``; the rows of the old year with the group of that year
                i = np.arange(*np.searchsorted(d["minute"], [lo, hi], side="right")) if hi > lo else np.arange(0)
                if not len(i):
                    continue
                X, w, mv = columns(n, i, v), .5 ** ((now - d["minute"][i]) / DAY / HALF), d["move"][i]
                use = np.abs(mv) > MOVE                                # false for a move that is not there
                every = (X * w[:, None].astype(np.float32)).T @ X
                for j in range(len(HS)):
                    no = ~use[:, j]
                    XX[n][j] += every - (X[no] * w[no, None].astype(np.float32)).T @ X[no]
                    Xy[n][j] += X[use[:, j]].T @ (w[use[:, j]] * np.sign(mv[use[:, j], j]))
                    W[n][j] += w[use[:, j]].sum()
        if now < YEAR[2020]:
            continue
        for j in range(len(HS)):
            pool = solve(sum(XX[n][j][:P, :P].astype(float) for n in plan[y]), sum(Xy[n][j][:P] for n in plan[y]), sum(W[n][j] for n in plan[y]))
            for k, n in enumerate(plan[y]):
                i = mine[y, n]
                i = i[(D[n]["minute"][i] >= now) & (D[n]["minute"][i] < then)]
                if not len(i):
                    continue
                w1, w2 = solve(XX[n][j][:P, :P].astype(float), Xy[n][j][:P], W[n][j]), solve(XX[n][j].astype(float), Xy[n][j], W[n][j])
                g = (D[n]["minute"][i] - YEAR[y]) // STEP
                for part in np.array_split(np.arange(len(i)), len(i) // 5000 + 1):
                    X = columns(n, i[part], y)
                    out[y]["alone"][k, g[part], j], out[y]["with the others"][k, g[part], j], out[y]["one for all"][k, g[part], j] = X[:, :P] @ w1, X @ w2, X[:, :P] @ pool
        print(f"{np.datetime64(now, 'm')}: {time.time() - t0:.0f} s", flush=True)
    top(out, plan, last)
    if save:
        np.savez(folder / "fast_scores.npz", **{f"{y}|{k}": v for y, q in out.items() for k, v in q.items()})
        print(f"saved, {time.time() - t0:.0f} s", flush=True)
    return out, plan


def top(out, plan, last):
    """The second ridge: 16 forecasts of the first formulas -> the sign of the move; one for all coins, trained every quarter on forecasts for days those formulas had not seen."""
    table, clock = {}, {}
    for y, q in out.items():
        a, b = q["alone"], plan[y].index("BTC")
        n = np.isfinite(a).sum(0, keepdims=True)
        rest = (np.nansum(a, 0, keepdims=True) - np.nan_to_num(a)) / np.maximum(n - np.isfinite(a), 1)
        table[y] = np.concatenate([a, np.broadcast_to(a[[b]], a.shape), rest, q["one for all"]], 2)
        clock[y] = YEAR[y] + STEP * np.arange(a.shape[1])
    for now, then in zip(QUARTERS[1:-1], QUARTERS[2:]):
        if now < minute("2020-07-01") or now >= last:
            continue
        XX, Xy, w0, big = np.zeros((4, 16, 16)), np.zeros((4, 16)), np.zeros(4), None
        for scale in (True, False):                                    # first the usual size of every forecast, then the sums
            s2, n2 = np.zeros(16), 0
            for y, X in table.items():
                m = clock[y] <= now - LATE
                if not m.any():
                    continue
                x = X[:, m].reshape(-1, 16)
                ok = np.isfinite(x).all(1)
                if scale:
                    s2, n2 = s2 + (x[ok].astype(float) ** 2).sum(0), n2 + ok.sum()
                    continue
                w = np.tile(.5 ** ((now - clock[y][m]) / DAY / HALF), len(X))
                for j in range(4):
                    v = out[y]["move"][:, m, j].ravel()
                    u = ok & (np.abs(v) > MOVE)
                    z = x[u] / big
                    XX[j], Xy[j], w0[j] = XX[j] + (z * w[u, None]).T @ z, Xy[j] + z.T @ (w[u] * np.sign(v[u])), w0[j] + w[u].sum()
            if scale:
                big = np.sqrt(s2 / n2)
        y = year_of(now)
        m = (clock[y] >= now) & (clock[y] < then)
        for j in range(4):
            out[y]["a model on top"][:, m, j] = table[y][:, m] / big @ solve(XX[j], Xy[j], w0[j])


def follow(up, down, need=2 * COST):
    """Coins or cash (horizon_s1): buy when some horizon promises more than a round trip costs, sell when a fall promises as much or no horizon promises a further gain."""
    pos, p = np.zeros(len(up)), 0.0
    for k, (a, b) in enumerate(zip(up.tolist(), down.tolist())):
        if a > need and a >= b:
            p = 1.0
        elif b > need and b > a or a <= 0:
            p = 0.0
        pos[k] = p
    return pos


def fair(y, z, parts=10, apart=3):
    """AUC over pairs of minutes with at least two whole parts of the month between them (auc_fair_s1), moves beyond 5 bps."""
    part, m = np.arange(len(y)) * parts // len(y), np.isfinite(z) & (np.abs(y) > MOVE)
    o = np.argsort(z[m], kind="stable")
    up, part = (y[m] > 0)[o], part[m][o]
    falls = np.zeros((len(o), parts))
    falls[np.arange(len(o)), part] = ~up
    below, far = np.cumsum(falls, 0), np.abs(np.subtract.outer(np.arange(parts), np.arange(parts))) >= apart
    won = np.zeros((parts, parts))
    np.add.at(won, part[up], below[up])
    pairs = np.outer(np.bincount(part[up], minlength=parts), np.bincount(part[~up], minlength=parts))
    n = (pairs * far).sum()
    return (won * far).sum() / n if n else np.nan


def student(x, level=.95):
    from scipy.stats import t
    x = x[np.isfinite(x)]
    n, s = len(x), x.std(ddof=1) / len(x) ** .5
    k = t.ppf((1 + level) / 2, n - 1) * s
    return dict(mean=float(x.mean()), lo=float(x.mean() - k), hi=float(x.mean() + k), up=int((x > 0).sum()), n=n, p=float(2 * t.sf(abs(x.mean() / s), n - 1)))


def promises(plan, Q, clock, years=range(2021, 2026)):
    """The score times the slope of the outcome on the score in earlier quarters, in bps; how large a call is, and the largest tenth of the year before (of bitcoin's calls, of all calls)."""
    root, slopes = np.sqrt(HS), {}
    say, size, bars = {f: {} for f in FORMS}, {f: {} for f in FORMS}, {f: {y: np.zeros((2, Q[y][f].shape[1], 4)) for y in years} for f in FORMS}
    for f in FORMS:
        for y in years:
            say[f][y], size[f][y] = np.full_like(Q[y][f], np.nan), np.abs(Q[y][f] * Q[y]["unit"][:, :, None] * root)
        for now, then in zip(QUARTERS[:-1], QUARTERS[1:]):
            if now < YEAR[2021]:
                continue
            sy, ss, past = np.zeros(4), np.zeros(4), ([], [])
            for v in Q:
                m = clock[v] <= now - LATE
                if m.any():
                    s, u = Q[v][f][:, m].astype(float), Q[v]["unit"][:, m, None] * root
                    b = np.clip(Q[v]["move"][:, m] / u, -3, 3)
                    ok = np.isfinite(s) & np.isfinite(b)
                    sy, ss = sy + np.where(ok, s * b, 0).sum((0, 1)), ss + np.where(ok, s * s, 0).sum((0, 1))
                    m = m & (clock[v] > now - 365 * DAY)
                    if m.any():
                        x = np.abs(Q[v][f][:, m] * Q[v]["unit"][:, m, None] * root)
                        past[0].append(x[plan[v].index("BTC")])
                        past[1].append(x.reshape(-1, 4))
            slope = sy / ss
            y = max(v for v in years if YEAR[v] <= now)
            m = (clock[y] >= now) & (clock[y] < then)
            say[f][y][:, m] = 1e4 * slope * Q[y][f][:, m] * Q[y]["unit"][:, m, None] * root
            bars[f][y][:, m] = np.stack([np.nanquantile(np.concatenate(x), .9, 0) for x in past])[:, None]
            slopes.setdefault(f, []).append(slope.tolist())
    return say, size, bars, slopes


def report(folder):
    S, folder = module(HERE / "slow.py", "slow_run"), Path(folder)
    plan = {int(y): [n for n, _ in p] for y, p in json.loads((folder / "plan.json").read_text(encoding="utf-8")).items()}
    with np.load(folder / "fast_scores.npz") as z:
        Q = {y: {k: z[f"{y}|{k}"] for k in (*FORMS, "move", "step", "unit")} for y in range(2020, 2026)}
    clock = {y: YEAR[y] + STEP * np.arange(Q[y]["unit"].shape[1]) for y in Q}
    L, J = [f"leaders: {plan}"], dict(plan=plan, auc={}, diff={}, tenth={}, account={}, rules={})
    years = range(2021, 2026)
    # 1. the AUC of every calendar month
    auc = {f: [] for f in FORMS}
    for y in years:
        month = (np.datetime64("1970-01-01T00:00") + clock[y].astype("timedelta64[m]")).astype("datetime64[M]")
        for m in np.unique(month):
            i = np.nonzero(month == m)[0]
            for f in FORMS:
                auc[f].append([[fair(np.nan_to_num(Q[y]["move"][k, i, j]), Q[y][f][k, i, j]) for j in range(4)] for k in np.argsort([n != "BTC" for n in plan[y]], kind="stable")])
    auc = {f: np.array(v) for f, v in auc.items()}                      # months x coins (bitcoin first) x horizons
    np.savez(HERE / "out/fast_auc.npz", **{f.replace(" ", "_"): v for f, v in auc.items()})
    who = {"bitcoin": lambda v: v[:, 0], "the other seven": lambda v: np.nanmean(v[:, 1:], 1), "all eight": lambda v: np.nanmean(v, 1)}
    for g, pick in who.items():
        L.append(f"\nAUC of moves beyond 5 bps, {g}, mean of {len(auc['alone'])} months, at 15 min, 1 h, 4 h, 24 h | mean of the four; below it the difference to 'alone'")
        for f in FORMS:
            v = pick(auc[f])
            a, d = [student(v[:, j]) for j in range(4)] + [student(v.mean(1))], [student((v - pick(auc["alone"]))[:, j]) for j in range(4)] + [student((v - pick(auc["alone"])).mean(1))] if f != "alone" else None
            J["auc"][f"{f}, {g}"], J["diff"][f"{f}, {g}"] = a, d
            L.append(f"  {f:16}" + " | ".join(f" {q['mean']:.4f} [{q['lo']:.4f}, {q['hi']:.4f}]" for q in a))
            if d:
                L.append(" " * 18 + " | ".join(f"{q['mean']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}]" for q in d))
    # 2. promises in bps, and the strictest tenth of the calls
    say, size, bars, J["slopes"] = promises(plan, Q, clock)
    n = (END - YEAR[2021]) // DAY
    draw = S.draws(n)

    def tenth(f, coins, g):
        r = []
        for j in range(4):
            num, den = np.zeros(n), np.zeros(n)
            for y in years:
                k = [i for i, c in enumerate(plan[y]) if coins(c)]
                w = (size[f][y][k, :, j] > bars[f][y][g, :, j]) & np.isfinite(Q[y]["move"][k, :, j])
                d = np.broadcast_to((clock[y] - YEAR[2021]) // DAY, w.shape)
                num += np.bincount(d[w], (np.sign(say[f][y][k, :, j]) * Q[y]["move"][k, :, j])[w], n) * 1e4
                den += np.bincount(d[w], minlength=n)
            b = num[draw].sum(1) / np.maximum(den[draw].sum(1), 1)
            r.append(dict(gross=float(num.sum() / den.sum()), ci=[float(q) for q in np.percentile(b, [2.5, 97.5])], calls=int(den.sum())))
        return r

    for i, (g, coins) in enumerate((("bitcoin", lambda c: c == "BTC"), ("all eight", lambda c: True))):
        L.append(f"\nthe strictest tenth of the calls, {g}: gross bps a trade at 15 min, 1 h, 4 h, 24 h [95%]; a round trip costs 20")
        for f in FORMS:
            r = J["tenth"][f"{f}, {g}"] = tenth(f, coins, i)
            L.append(f"  {f:16}" + " | ".join(f" {q['gross']:+6.1f} [{q['ci'][0]:+.1f}, {q['ci'][1]:+.1f}]" for q in r))

    # 3. the account that knows its costs, coins or cash
    def account(f, coins, cost=COST, parts=8):
        x, trips, inside = np.zeros(n), 0.0, 0.0
        for y in years:
            for k, c in enumerate(plan[y]):
                if not coins(c):
                    continue
                ok = np.isfinite(Q[y]["step"][k])
                step, d = 1e4 * Q[y]["step"][k, ok].astype(float), (clock[y][ok] - YEAR[2021]) // DAY
                if f == "hold":
                    pos = np.ones(len(step))
                else:
                    s = np.nan_to_num(say[f][y][k, ok])
                    pos = follow(s.max(1), (-s).max(1), 2 * cost)
                turn = np.abs(np.diff(pos, prepend=0.0))
                turn[-1] += pos[-1]
                x += np.bincount(d, pos * step - cost * turn, n) / 1e4 / parts
                trips, inside = trips + turn.sum() / 2, inside + pos.sum() / parts
        return x, trips / n * 365, inside * STEP / DAY / n

    for g, coins, parts in (("bitcoin", lambda c: c == "BTC", 1), ("all eight", lambda c: True, 8)):
        A = {f: account(f, coins, parts=parts) for f in ("hold", *FORMS)}
        D = {f: S.sharpe(v[0][draw]) for f, v in A.items()}
        L.append(f"\nthe account that knows its costs, {g}, coins or cash, 10 bps a side")
        for f, (x, trips, inside) in A.items():
            eq, year = np.cumprod(1 + x), (np.datetime64("2021-01-01") + np.arange(n)).astype("datetime64[Y]").astype(int) + 1970
            q = J["account"][f"{f}, {g}"] = dict(sharpe=float(S.sharpe(x)), ci=[float(v) for v in np.percentile(D[f], [2.5, 97.5])], year=float(eq[-1] ** (365 / n) - 1), fall=float((1 - eq / np.maximum.accumulate(np.maximum(eq, 1))).max()), trips=float(trips), invested=float(inside),
                                                 more=float(S.sharpe(x) - S.sharpe(A["hold"][0])), more_ci=[float(v) for v in np.percentile(D[f] - D["hold"], [2.5, 97.5])], p=float(min(1.0, 2 * min((D[f] <= D["hold"]).mean(), (D[f] >= D["hold"]).mean()) + 1 / len(draw))),
                                                 years={int(v): float(np.prod(1 + x[year == v]) - 1) for v in years})
            L.append(f"  {f:16} Sharpe {q['sharpe']:+.2f} [{q['ci'][0]:+.2f}, {q['ci'][1]:+.2f}], against holding {q['more']:+.2f} [{q['more_ci'][0]:+.2f}, {q['more_ci'][1]:+.2f}] | a year {100 * q['year']:+.0f}% | deepest fall {100 * q['fall']:.0f}% | {trips:.0f} round trips a year, invested {100 * inside:.0f}% | "
                     + " ".join(f"{v}: {100 * w:+.0f}%" for v, w in q["years"].items()))
    # 4. the rules of both parts, one family
    J["rules"] = dict(F1=J["diff"]["with the others, bitcoin"][0], F2=J["diff"]["a model on top, bitcoin"][0], F3=J["diff"]["one for all, all eight"][4], F4=J["diff"]["a model on top, all eight"][4],
                      F5={"mean": J["account"]["a model on top, all eight"]["more"], "lo": J["account"]["a model on top, all eight"]["more_ci"][0], "hi": J["account"]["a model on top, all eight"]["more_ci"][1], "p": J["account"]["a model on top, all eight"]["p"]})
    every = {k: (v["p"], v["mean"]) for k, v in J["rules"].items()} | {k: (v["p"], v["diff"]) for k, v in json.loads((HERE / "out/slow.json").read_text(encoding="utf-8"))["rules"].items()}
    L.append("\nthe ten rules, Holm:")
    worst = 0.0
    for i, (k, (p, d)) in enumerate(sorted(every.items(), key=lambda q: q[1])):
        worst = max(worst, min(1.0, p * (len(every) - i)))
        L.append(f"  {k}: {d:+.4f}, p {p:.4f}, corrected {worst:.4f} -> " + ("not shown" if worst >= .05 else "shown to be better" if d > 0 else "shown to be WORSE"))
        J.setdefault("holm", {})[k] = worst
    (HERE / "out/fast.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    (HERE / "out/fast.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def cut(folder):
    """Two runs, one on data up to July 2021 and one on data that end an hour and ten minutes after the training of 2021-04-01: every forecast that both make must be equal."""
    (x, _), (y, _) = (main(folder, minute(d) - FIRST, False) for d in ("2021-07-01", "2021-04-01T01:10"))
    worst, n, fresh = 0.0, 0, 0
    for v in (2020, 2021):
        clock = YEAR[v] + STEP * np.arange(x[v]["unit"].shape[1])
        m = clock < minute("2021-04-01T01:05")
        for f in FORMS:
            p, q = x[v][f][:, m], y[v][f][:, m]
            assert (np.isfinite(p) == np.isfinite(q)).all()
            worst, n, fresh = max(worst, float(np.nanmax(np.abs(p - q)))), n + int(np.isfinite(p).sum()), fresh + int(np.isfinite(p[:, clock[m] >= minute("2021-04-01")]).sum())
    print(f"{n} forecasts, {fresh} of them in the first hour after a training; largest change {worst:.1e}")
    assert fresh > 0 and worst < 1e-4


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"report": report, "cut": cut}.get(sys.argv[-1], main)(sys.argv[1])
